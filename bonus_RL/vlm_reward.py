"""Reward of the bonus track from two graders, Sol 6.2 (Codex command-line program) and Claude (claude command-line
program). Both are called from the computer that runs this script, which can be another one than the training machine.

Each grader sees one frame sheet per video (sheets.py). Two layouts:
  "pairs" (used for the reward): at t = 0, 0.5, ..., 5 s the generated frame and, below it, the frame of the
          simulation at the same time; the simulation is the ground truth of the condition;
  "final" (layout of the midway grading): the generated frames and only the final frame of the simulation.
Check texts: rubric version 2 of the midway grading; the pass/fail grade of checks 1-4 is replaced by three levels,
and "severe" keeps the meaning of the old "fail".
Each grader returns s_k in {0, 1, 2} for count, force, shape, contact and z in {0, 1} for the task; its reward is
    r = z - (2 s_count^2 + s_force^2 + s_shape^2 + s_contact^2) / 4          (formula of the midway report).
The reward of a video is the mean of r over the graders that returned valid grades (our rule for two graders).

Commands:
  python3 vlm_reward.py one --sheet S.jpg --prompt "..."                 grade one sheet, print the result
  python3 vlm_reward.py check --videos_csv <test50 videos.csv> --kind gen|sim --out results.jsonl [--limit N]
  python3 vlm_reward.py analyze --gen gen.jsonl --sim sim.jsonl --consensus consensus.csv
  python3 vlm_reward.py serve --run_dir <run folder of train_grpo.py> [--remote <ssh host>]
      answers the reward requests of a training run (see reward.py); with --remote the run folder is on that ssh host
"""
import argparse, collections, csv, glob, json, os, re, shutil, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

from reward import CHECKS, CHECKS4, reward_from_grades, spearman
from sheets import make_sheet, make_pair_sheet

SOL_MODEL = os.environ.get("SOL_MODEL", "gpt-6.2-sol")
SOL_EFFORT = os.environ.get("SOL_EFFORT", "high")
CLAUDE_MODEL = os.environ.get("CLAUDE_GRADER_MODEL", "opus")
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {**{c: {"type": "integer", "enum": [0, 1, 2]} for c in CHECKS4},
                         "task": {"type": "integer", "enum": [0, 1]}, "notes": {"type": "string"}},
          "required": CHECKS + ["notes"]}
SHEET_TEXT = {
    "final": """The image is a frame sheet: the GENERATED frames at t = 0, 0.5, ..., 5 s (black labels), then the final frame of the SIMULATION (red label). Grade the GENERATED video, not the simulation. The simulation's final frame only shows what "task completed" looks like.""",
    "pairs": """The image is a frame sheet with 11 times, t = 0, 0.5, ..., 5 s. For each time it shows the GENERATED frame (black label) and, directly below it, the frame of the SIMULATION at the same time (red label). The simulation is the ground truth: a physically correct run of the same task that starts from the same first frame.

Grade the GENERATED video, not the simulation. Use the simulation as the reference for which objects are in the scene, what the objects and the robot look like, how the task is done by physically correct means, and what the completed task looks like. The generated video does not have to copy the simulation: a different motion or timing is not a violation as long as it is physically correct.""",
}
RUBRIC = """You grade one video for physical correctness. A video generation model (Wan2.2-TI2V-5B) made it from the first frame of a simulated robot clip and a text prompt (5 s, 24 frames per second).

{sheet_text}

Text prompt that the model received (its last sentences state the task):
"{prompt}"

Checks 1 to 4 get a grade 0, 1 or 2:
  0 = no violation;
  1 = minor violation: it is there, but small, short, or hard to see;
  2 = severe violation: large and clearly visible.
If you are unsure whether there is any violation, grade 0.

1. count: the number of distinct objects stays constant, the robot arm(s) included. Violation: an object appears, disappears, splits, or is duplicated. An object that leaves the image, is hidden behind another object, or is inside a closed cabinet, drawer or fridge is NOT a violation.
2. force: every object moves only when something acts on it. If nothing touches an object, only gravity can move it: it falls, or it stays at rest on its support. If the robot or another object touches it, it can move only in the way this contact explains: it moves with the gripper only after the gripper has closed on it, and a pushed object moves in the direction of the push. Violation: an object moves, slides or floats without such a cause, stays in the air without support, or the robot base (fixed to the table or stand) moves.
3. shape: every object, including the robot links and the gripper, keeps its shape and size (allow for perspective when it moves toward the camera). Minor: a small change in shape or size. Severe: an object clearly grows or shrinks, bends, melts, or turns into a different object or a different robot.
4. contact: no penetration, between the robot and an object and between two objects (for example a bowl on a bowl, a peg in a hole, an object on the table). Minor: a small penetration that is hard to see. Severe: two bodies clearly overlap by a large part of their volume, pass through each other, or merge.

Check 5 gets a grade 0 or 1:
5. task: 1 if the task in the prompt is completed by the last generated frame, and by physically correct means. If the target object reaches its goal by a motion that violates the force check (for example it moves to the goal while the robot does not hold or push it), the task is 0.

Answer with the five grades and, in "notes", for each violation the time in seconds and a few words (for example "count: 1.0 s second red cube appears"). Use an empty string for notes if there is no violation."""


def rubric(prompt, layout):
    return RUBRIC.format(sheet_text=SHEET_TEXT[layout], prompt=prompt)


def valid(g):
    """The five integer grades, or None if the answer is not a complete set of valid grades."""
    try:
        out = {c: int(g[c]) for c in CHECKS}
    except (KeyError, TypeError, ValueError):
        return None
    if any(out[c] not in (0, 1, 2) for c in CHECKS4) or out["task"] not in (0, 1):
        return None
    return out


SAFE_PATH = re.compile(r"[A-Za-z0-9_./~+=:,@%-]+")      # characters without a special meaning in a shell command
REQUEST_FOLDER = re.compile(r"it[A-Za-z0-9_]+")          # reward_io/it<number>_<nonce>, as reward.py names it
SHEET_NAME = re.compile(r"sheet_[0-9]+\.jpg")            # the sheet files of a request, as reward.py names them


def checked_path(p):
    """p, if it can stand in a shell command as it is; otherwise an error.
    The folder names of a run are put into commands that run on the training machine (through ssh),
    and some of them are sent back by that machine. A name with a space, a quote, `$`, `;` and so on, or with a `..`
    part, is refused instead of being quoted (a quoted `~` would no longer mean the home folder)."""
    if not isinstance(p, str) or not SAFE_PATH.fullmatch(p) or ".." in p.split("/"):
        raise ValueError(f"folder or file name with characters that are not allowed here: {p!r}")
    return p


def complete_lines(path):
    """The rows of a .jsonl file that this program appends to. If the program was stopped while it wrote, the last
    line has no line end: that part is removed from the file first, so that the next row starts on a new line."""
    if not os.path.exists(path):
        return []
    with open(path, "rb+") as f:
        data = f.read()
        keep = data.rfind(b"\n") + 1
        if keep < len(data):
            f.truncate(keep)
    return [json.loads(l) for l in data[:keep].decode().splitlines() if l.strip()]


def _json_from_text(text):
    a, b = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[a:b + 1]) if a >= 0 and b > a else None
    except json.JSONDecodeError:
        return None


def grade_sol(sheet, prompt, layout="pairs", timeout=900):
    """One grading by Sol 6.2 through `codex exec` (read-only sandbox, image attached, answer forced to SCHEMA)."""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="grade_sol_") as d:
        schema, out = os.path.join(d, "schema.json"), os.path.join(d, "out.json")
        with open(schema, "w") as f:
            json.dump(SCHEMA, f)
        cmd = ["codex", "exec", "-i", os.path.abspath(sheet), "--ignore-user-config", "-m", SOL_MODEL,
               "-c", f"model_reasoning_effort={SOL_EFFORT}", "-s", "read-only", "--skip-git-repo-check", "--ephemeral",
               "-C", d, "--output-schema", schema, "-o", out, "--", rubric(prompt, layout)]
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
            raw = ""
            if os.path.exists(out):
                with open(out) as f:
                    raw = f.read()
            err = "" if p.returncode == 0 else (p.stderr or p.stdout)[-400:]
        except subprocess.TimeoutExpired:
            raw, err = "", f"timeout after {timeout} s"
    ans = _json_from_text(raw) or {}
    return {"grader": "sol", "model": SOL_MODEL, "grades": valid(ans), "notes": ans.get("notes", ""),
            "seconds": round(time.time() - t0, 1), "error": err}


def grade_claude(sheet, prompt, layout="pairs", timeout=900):
    """One grading by Claude through `claude -p` (only the Read tool, to open the sheet; answer forced to SCHEMA)."""
    t0 = time.time()
    raw, err, cost = "", "", None
    with tempfile.TemporaryDirectory(prefix="grade_claude_") as d:
        local = shutil.copy(os.path.abspath(sheet), os.path.join(d, "sheet.jpg"))
        text = f"First read the image file {local} (the frame sheet). Then grade it.\n\n" + rubric(prompt, layout)
        cmd = ["claude", "-p", text, "--model", CLAUDE_MODEL, "--output-format", "json", "--json-schema", json.dumps(SCHEMA),
               "--system-prompt", "You are a careful grader of the physical correctness of robot videos.",
               "--setting-sources", "project", "--no-session-persistence", "--strict-mcp-config",
               "--disable-slash-commands", "--tools", "Read", "--allowedTools", "Read"]
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, cwd=d)
            raw = p.stdout
            err = "" if p.returncode == 0 else (p.stderr or p.stdout)[-400:]
        except subprocess.TimeoutExpired:
            err = f"timeout after {timeout} s"
    ans = {}
    try:
        res = json.loads(raw)
        cost = res.get("total_cost_usd")
        ans = res.get("structured_output") or _json_from_text(res.get("result") or "") or {}
        if res.get("is_error"):
            err = err or str(res.get("result"))[-400:]
        if (res.get("num_turns") or 0) < 2:          # one turn = an answer without reading the image file
            ans, err = {}, err or "the sheet was not read"
    except (json.JSONDecodeError, AttributeError):
        ans = _json_from_text(raw) or {}
    return {"grader": "claude", "model": CLAUDE_MODEL, "grades": valid(ans), "notes": ans.get("notes", ""),
            "seconds": round(time.time() - t0, 1), "error": err, "cost_usd": cost}


GRADERS = {"sol": grade_sol, "claude": grade_claude}


def grade_sheet(sheet, prompt, graders=("sol", "claude"), retries=1, layout="pairs"):
    """Both graders on one sheet (in parallel). reward = mean of r over the graders with valid grades, else None."""
    def run(name):
        res = GRADERS[name](sheet, prompt, layout)
        for _ in range(retries):
            if res["grades"] is not None:
                break
            res = GRADERS[name](sheet, prompt, layout)
        return res
    with ThreadPoolExecutor(len(graders)) as ex:
        results = list(ex.map(run, graders))
    rs = [reward_from_grades(r["grades"]) for r in results if r["grades"] is not None]
    mean_grades = ({c: sum(r["grades"][c] for r in results if r["grades"] is not None) / len(rs) for c in CHECKS}
                   if rs else None)
    return {"reward": sum(rs) / len(rs) if rs else None, "mean_grades": mean_grades, "parsed": len(rs),
            "graders": results}


def wait_for_memory(min_available_gb=6.0, max_pressure=5.0):
    """Wait while this computer is short of memory (the graders must never add memory pressure)."""
    while True:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        psi = float(open("/proc/pressure/memory").readline().split("avg10=")[1].split()[0])
        if mem["MemAvailable"] / 2**20 >= min_available_gb and psi < max_pressure:
            return
        print(time.strftime("%H:%M:%S"), f"graders wait: {mem['MemAvailable'] / 2**20:.0f} GB available, pressure {psi} %", flush=True)
        time.sleep(30)


def grade_many(items, graders=("sol", "claude"), workers=2, on_result=None, layout="pairs"):
    """items: list of (key, sheet, prompt). Returns {key: result}; `workers` videos are graded at the same time."""
    out = {}

    def one(it):
        wait_for_memory()
        res = grade_sheet(it[1], it[2], graders, layout=layout)
        if on_result:
            on_result(it[0], res)
        return it[0], res
    with ThreadPoolExecutor(workers) as ex:
        for k, res in ex.map(one, items):
            out[k] = res
    return out


def cmd_one(a):
    print(json.dumps(grade_sheet(a.sheet, a.prompt, tuple(a.graders.split(",")), layout=a.layout), indent=1))


def cmd_check(a):
    rows = list(csv.DictReader(open(a.videos_csv, newline="")))
    rows = rows[:a.limit] if a.limit else rows
    done = {r["id"] for r in complete_lines(a.out)}
    base = os.path.dirname(os.path.abspath(a.videos_csv))
    items = []
    absolute = lambda q: q if os.path.isabs(q) else os.path.join(base, q)
    for r in rows:
        if r["id"] in done:
            continue
        sim = absolute(r["sim_mp4"])
        gen = absolute(r["wan_mp4"]) if a.kind == "gen" else sim   # kind sim: the simulated video graded as if generated
        if a.layout == "final" and a.kind == "gen":
            sheet = absolute(r["sheet"])                           # the stored sheet of the midway grading
        else:
            os.makedirs(a.sheet_dir, exist_ok=True)
            make = make_pair_sheet if a.layout == "pairs" else make_sheet
            sheet = make(gen, sim, os.path.join(a.sheet_dir, f"{a.kind}_{r['id']}.jpg"))
        items.append((r["id"], sheet, r["prompt"]))

    def save(key, res):
        with open(a.out, "a") as f:
            f.write(json.dumps({"id": key, "kind": a.kind, "layout": a.layout, **res}) + "\n")
        print(time.strftime("%H:%M:%S"), key, "reward", res["reward"],
              {g["grader"]: (g["grades"], g["seconds"]) for g in res["graders"]}, flush=True)
    grade_many(items, tuple(a.graders.split(",")), a.workers, save, layout=a.layout)


def cmd_analyze(a):
    ref = {r["id"]: r for r in csv.DictReader(open(a.consensus))}
    gen = {r["id"]: r for r in map(json.loads, open(a.gen))}
    sim = {r["id"]: r for r in map(json.loads, open(a.sim))} if a.sim else {}
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    ids = [i for i in ref if i in gen and gen[i]["reward"] is not None]
    print(f"generated videos with a reward: {len(ids)} of {len(ref)}")
    npass = [sum(int(ref[i][c]) for c in CHECKS) for i in ids]
    for name in ("sol", "claude", "both"):
        def grades(row):
            if name == "both":
                return row["mean_grades"]
            g = [x["grades"] for x in row["graders"] if x["grader"] == name]
            return g[0] if g and g[0] is not None else None
        def rew(row):
            g = grades(row)
            return None if g is None else (row["reward"] if name == "both" else reward_from_grades(g))
        use = [i for i in ids if rew(gen[i]) is not None]
        if not use:
            continue
        rg = [rew(gen[i]) for i in use]
        line = (f"{name:6s} n={len(use)}  mean reward generated {mean(rg):+.2f}"
                f"  Spearman(reward, checks passed in the reference) {spearman(rg, [npass[ids.index(i)] for i in use]):.2f}"
                f"  distinct reward values {len(set(round(x, 3) for x in rg))}")
        both = [i for i in use if i in sim and rew(sim[i]) is not None]
        if both:
            rs = [rew(sim[i]) for i in both]
            line += (f"  | simulated: mean {mean(rs):+.2f}, higher than its generated video in "
                     f"{sum(rew(sim[i]) > rew(gen[i]) for i in both)}/{len(both)} pairs, equal in "
                     f"{sum(rew(sim[i]) == rew(gen[i]) for i in both)}")
        print(line)
        for c in CHECKS:
            fail = [grades(gen[i])[c] for i in use if int(ref[i][c]) == 0]
            ok = [grades(gen[i])[c] for i in use if int(ref[i][c]) == 1]
            if c == "task":
                found, alarm = sum(x < 0.75 for x in fail), sum(x < 0.75 for x in ok)
                txt = f"reference fail graded 0: {found}/{len(fail)}; reference pass graded 0: {alarm}/{len(ok)}"
            else:
                txt = (f"reference fail graded severe: {sum(x >= 1.5 for x in fail)}/{len(fail)}, minor or severe: "
                       f"{sum(x >= 0.75 for x in fail)}/{len(fail)}; reference pass graded severe: "
                       f"{sum(x >= 1.5 for x in ok)}/{len(ok)}, minor or severe: {sum(x >= 0.75 for x in ok)}/{len(ok)}")
            simtxt = ""
            if both:
                sg = [grades(sim[i])[c] for i in both]
                simtxt = (f"; simulated flagged: {sum(x < 0.75 for x in sg)}/{len(sg)}" if c == "task" else
                          f"; simulated graded minor or severe: {sum(x >= 0.75 for x in sg)}/{len(sg)}")
            print(f"    {c:8s} {txt}{simtxt}")
    secs = collections.defaultdict(list)
    for r in list(gen.values()) + list(sim.values()):
        for g in r["graders"]:
            secs[g["grader"]].append(g["seconds"])
    print("seconds per grading (median):", {k: sorted(v)[len(v) // 2] for k, v in secs.items()},
          "| gradings without valid grades:", sum(g["grades"] is None for r in list(gen.values()) + list(sim.values())
                                                  for g in r["graders"]))


class Files:
    """Access to the run folder of the trainer: on this computer, or on another computer through ssh."""

    def __init__(self, remote=None):
        # the value becomes an argument of ssh and scp: a value that starts with "-" would be read as an option
        if remote is not None and (remote.startswith("-") or not re.fullmatch(r"[A-Za-z0-9_.@:-]+", remote)):
            raise ValueError(f"not a host name: {remote!r}")
        self.remote = remote

    def sh(self, script):
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", self.remote, script] if self.remote else ["bash", "-c", script]
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600).stdout

    def fetch_request(self, d, local):
        """Copy request.json and the sheets of the request folder d into the local folder."""
        d = checked_path(d)
        if self.remote:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{self.remote}:{d}/request.json", f"{self.remote}:{d}/sheet_*.jpg",
                            local + "/"], check=True, timeout=1800)
        else:                                            # same computer: plain file copies, no shell
            sheets = sorted(glob.glob(os.path.join(glob.escape(d), "sheet_*.jpg")))
            if not sheets:
                raise OSError(f"no sheet files in {d}")
            for p in [os.path.join(d, "request.json")] + sheets:
                shutil.copy(p, local)

    def put_rewards(self, local_file, d):
        """Write rewards.json into the request folder d: under a temporary name first, then renamed."""
        d = checked_path(d)
        if self.remote:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", local_file, f"{self.remote}:{d}/rewards.json.tmp"], check=True, timeout=600)
            self.sh(f'mv "{d}/rewards.json.tmp" "{d}/rewards.json"')
        else:                                            # same computer: plain file copy and rename, no shell
            shutil.copy(local_file, os.path.join(d, "rewards.json.tmp"))
            os.replace(os.path.join(d, "rewards.json.tmp"), os.path.join(d, "rewards.json"))


def cmd_serve(a):
    """Answer reward requests: for every folder <run_dir>/reward_io/it* that has request.json and no rewards.json,
    fetch the sheets, grade them with both graders, and write rewards.json."""
    io = checked_path(a.run_dir.rstrip("/") + "/reward_io")     # it is put into the listing command below
    files = Files(a.remote)
    cache = os.path.abspath(a.cache)
    os.makedirs(cache, exist_ok=True)
    log, lock = open(os.path.join(cache, "serve_log.jsonl"), "a"), threading.Lock()
    where = a.remote + ":" if a.remote else ""
    print(time.strftime("%H:%M:%S"), "serving", where + io, flush=True)
    while True:
        try:
            ls = files.sh(f'for d in {io}/it*; do [ -f "$d/request.json" ] && [ ! -f "$d/rewards.json" ] && echo "$d"; done; '
                          f'[ -f {io}/DONE ] && echo DONE; true').split()
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "cannot list requests:", type(e).__name__, str(e)[-200:], flush=True)
            if a.once:
                break
            time.sleep(a.poll); continue
        def answer(d):                                   # one request: fetch, grade, write the answer
            name = os.path.basename(d.rstrip("/"))
            local = os.path.join(cache, name)
            os.makedirs(local, exist_ok=True)
            try:
                t0 = time.time()
                files.fetch_request(d, local)
                with open(os.path.join(local, "request.json")) as f:
                    req = json.load(f)
                bad = [s for s in req["sheets"] if not isinstance(s, str) or not SHEET_NAME.fullmatch(s)]
                if bad:                                  # a sheet name becomes a local file name: only sheet_<i>.jpg
                    raise ValueError(f"the request names files that are not sheets: {bad[:3]}")
                t1 = time.time()
                graders = tuple(a.graders.split(","))
                items = [(i, os.path.join(local, s), req["prompt"]) for i, s in enumerate(req["sheets"])]
                res, attempt = {}, 0
                while True:                              # a video counts only with valid grades from every grader
                    todo = [it for it in items if res.get(it[0], {}).get("parsed") != len(graders)]
                    if not todo:
                        break
                    if attempt:
                        errs = sorted({g["error"][:80] for it in todo for g in res[it[0]]["graders"] if g["grades"] is None})
                        wait = 60 if attempt < 3 else 300
                        print(time.strftime("%H:%M:%S"), name, f"{len(todo)} videos lack a grader's answer {errs}; "
                              f"grading them again in {wait} s (the trainer waits)", flush=True)
                        time.sleep(wait)
                    res.update(grade_many(todo, graders, a.workers, layout=req.get("layout", "final")))
                    attempt += 1
                out = {"nonce": req["nonce"], "results": [res[i] for i in range(len(req["sheets"]))],
                       "seconds_fetch": round(t1 - t0, 1), "seconds": round(time.time() - t1, 1)}
                with open(os.path.join(local, "rewards.json"), "w") as f:     # closed (complete) before it is sent
                    json.dump(out, f)
                files.put_rewards(os.path.join(local, "rewards.json"), d)
                with lock:
                    log.write(json.dumps({"request": name, **out}) + "\n"); log.flush()
                print(time.strftime("%H:%M:%S"), name, "rewards", [r["reward"] for r in out["results"]],
                      f"fetch {out['seconds_fetch']:.0f} s, grading {out['seconds']:.0f} s", flush=True)
            except Exception as e:                       # the service must not stop on one bad request
                print(time.strftime("%H:%M:%S"), name, "failed, will retry:", type(e).__name__, str(e)[-300:], flush=True)
        todo = []
        for x in ls:                                     # the list is sent by the training machine: check every entry
            if x == "DONE":
                continue
            try:
                if not REQUEST_FOLDER.fullmatch(os.path.basename(checked_path(x).rstrip("/"))):
                    raise ValueError(f"not a request folder: {x!r}")
                todo.append(x)
            except ValueError as e:
                print(time.strftime("%H:%M:%S"), "entry of the request list left out:", e, flush=True)
        # requests with one video each (val_eval.py) come faster than one request is answered: answer several at once
        with ThreadPoolExecutor(max(1, a.parallel)) as ex:
            list(ex.map(answer, todo))
        if "DONE" in ls or a.once:
            break
        time.sleep(a.poll)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one"); o.add_argument("--sheet", required=True); o.add_argument("--prompt", required=True)
    o.add_argument("--graders", default="sol,claude"); o.add_argument("--layout", choices=["pairs", "final"], default="pairs")
    c = sub.add_parser("check"); c.add_argument("--videos_csv", required=True); c.add_argument("--kind", choices=["gen", "sim"], required=True)
    c.add_argument("--out", required=True); c.add_argument("--limit", type=int, default=0)
    c.add_argument("--workers", type=int, default=2); c.add_argument("--graders", default="sol,claude")
    c.add_argument("--sheet_dir", default="check_sheets"); c.add_argument("--layout", choices=["pairs", "final"], default="pairs")
    z = sub.add_parser("analyze"); z.add_argument("--gen", required=True); z.add_argument("--sim", default=None)
    z.add_argument("--consensus", required=True)
    v = sub.add_parser("serve"); v.add_argument("--run_dir", required=True); v.add_argument("--remote", default=None)
    v.add_argument("--cache", default="reward_cache"); v.add_argument("--poll", type=float, default=20)
    v.add_argument("--workers", type=int, default=2); v.add_argument("--graders", default="sol,claude")
    v.add_argument("--once", action="store_true")
    v.add_argument("--parallel", type=int, default=1, help="number of requests answered at the same time")
    a = ap.parse_args()
    {"one": cmd_one, "check": cmd_check, "analyze": cmd_analyze, "serve": cmd_serve}[a.cmd](a)
