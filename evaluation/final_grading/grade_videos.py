"""Grade a folder of generated test videos with the five checks (count, force, shape, contact, task).

Graders: Claude Opus 5.5 (`claude -p`, model claude-opus-5-5) and Sol 6.2 (`codex exec`, model gpt-6.2-sol,
reasoning effort high). Rubric: version 2 of the midway grading, ../grading/rubric_v2.md.
Frame sheet: as ../grading/make_sheets.py: generated frames at t = 0, 0.5, ..., 5 s and the simulation's final
frame. Each grader may decode more frames of the generated video with ffmpeg, as the rubric allows.

Inputs of the step prepare:
  --generated  folder with the generated videos <id>_wan.mp4 (121 frames, 832 x 480)
  --simulated  folder with the simulated test videos <id>.mp4 (121 frames, 832 x 480)
  --prompts    JSON file {id: {condition: prompt}}; the prompt of --condition is the one the model received
  --test-list  ids, groups and order of the test videos (default: ../grading/videos.csv, the midway list)
Every step reads and writes the grading folder G given by --grading-dir. --condition defaults to the name of G.

Steps, in this order:
  prepare   videos.csv (id, group, prompt, sheet, wan_mp4, sim_mp4; video paths relative to G) and sheets/<id>.jpg
  round1    each grader grades every video on its own -> grades_<grader>.csv (id,count,force,shape,contact,task,notes)
  compare   disagreements.csv (id,check,sol,claude,sol_notes,claude_notes), agreement per check
  round2    each grader decides each disagreement again after reading both notes -> round2_<grader>.csv
  strips    for decisions still open: generated and simulated frames at the times both reasons cite
            -> adjudication_strips/NN_<check>_<id>.jpg; the decision after looking at them goes into adjudication.csv
  consensus round-1 agreement, else round-2 agreement, else adjudication.csv, and human_review.csv (if present)
            replaces any of them -> consensus.csv, pass rates
  videos    side-by-side videos (simulation | generated) of every video with a disagreement -> disagreement_videos/

Usage:
  python3 grade_videos.py prepare --grading-dir G --generated DIR --simulated DIR --prompts prompts.json
  python3 grade_videos.py round1 --grading-dir G [--grader claude|sol|both] [--workers 3]
  python3 grade_videos.py compare --grading-dir G
  python3 grade_videos.py round2 --grading-dir G [--grader claude|sol|both] [--workers 3]
  python3 grade_videos.py strips --grading-dir G
  python3 grade_videos.py consensus --grading-dir G
  python3 grade_videos.py videos --grading-dir G
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, tempfile, textwrap, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
RUBRIC = os.path.join(HERE, "..", "grading", "rubric_v2.md")
TEST_LIST = os.path.join(HERE, "..", "grading", "videos.csv")
CHECKS = ["count", "force", "shape", "contact", "task"]
GRADERS = ("claude", "sol")
CLAUDE_MODEL = "claude-opus-5-5"
SOL_MODEL, SOL_EFFORT = "gpt-6.2-sol", "high"
FR = list(range(0, 121, 12))
CW, CH = 416, 240
rd = lambda p: list(csv.DictReader(open(p)))


def video_path(G, p):
    """Path of a video listed in videos.csv: relative to the grading folder G (absolute paths stay as they are)."""
    return os.path.join(G, p)


def read_video(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 480, 832, 3)


# ----------------------------------------------------------------------------------------------- prepare
def prepare(a):
    G = a.grading_dir
    for name in ("generated", "simulated", "prompts"):
        if not getattr(a, name):
            sys.exit(f"prepare needs --{name}")
    os.makedirs(os.path.join(G, "sheets"), exist_ok=True)
    shutil.copy(RUBRIC, os.path.join(G, "rubric.md"))      # the rubric used, kept next to the grades
    prompts = json.load(open(a.prompts))
    rows = []
    for m in rd(a.test_list):          # same ids and order as the midway grading
        i = m["id"]
        if a.condition not in prompts.get(i, {}):
            continue
        rows.append({"id": i, "group": m["group"], "prompt": prompts[i][a.condition], "sheet": f"sheets/{i}.jpg",
                     "wan_mp4": os.path.relpath(os.path.join(a.generated, f"{i}_wan.mp4"), G),
                     "sim_mp4": os.path.relpath(os.path.join(a.simulated, f"{i}.mp4"), G)})
    missing = [r["id"] for r in rows if not os.path.isfile(video_path(G, r["wan_mp4"]))]
    if missing:
        sys.exit(f"{len(missing)} generated videos missing, e.g. {missing[:3]}")
    missing = [r["id"] for r in rows if not os.path.isfile(video_path(G, r["sim_mp4"]))]
    if missing:
        sys.exit(f"{len(missing)} simulated videos missing, e.g. {missing[:3]}")
    for r in rows:
        wan, sim = read_video(video_path(G, r["wan_mp4"])), read_video(video_path(G, r["sim_mp4"]))
        assert len(wan) == 121 and len(sim) == 121, r["id"]
        cells = [(f"GENERATED t={i/24:.1f} s", wan[i]) for i in FR] + [("SIMULATION final frame (reference)", sim[-1])]
        W = Image.new("RGB", (CW * 4, (CH + 18) * 3), "white"); d = ImageDraw.Draw(W)
        for k, (lab, f) in enumerate(cells):
            x, y = (k % 4) * CW, (k // 4) * (CH + 18)
            W.paste(Image.fromarray(f).resize((CW, CH)), (x, y + 18))
            d.text((x + 4, y + 3), lab, fill="red" if "SIM" in lab else "black")
        W.save(os.path.join(G, r["sheet"]), quality=88)
    with open(os.path.join(G, "videos.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "group", "prompt", "sheet", "wan_mp4", "sim_mp4"])
        w.writeheader(); w.writerows(rows)
    print(a.condition, len(rows), "sheets written")


# ------------------------------------------------------------------------------------------ grader calls
def rubric_body():
    """Rubric version 2 from its first paragraph to the end of the five checks (the CSV output part is replaced)."""
    t = open(RUBRIC).read()
    t = t[t.index("Each test video"):t.index("## Output")]
    t = re.sub(r"Inputs per video \(see `videos.csv`\):\n(- .*\n)+", "{inputs}", t)
    assert "{inputs}" in t
    return t.strip()


# The texts below are sent to the graders unchanged. The sentence on "Physical laws:", "Physical rules:" and
# "Timing from the physics simulation" names the texts that the physics-prompt conditions append to the prompt;
# it is also sent when the prompt has no appended text.
INPUTS = """Inputs for this video (all in the current folder):
- `sheet.jpg`: one image with the generated frames at t = 0, 0.5, ..., 5 s and the simulation's final frame (red label).
- `generated.mp4`: the generated video. You may decode more frames with ffmpeg (into this folder) if the frame sheet is not enough.
- prompt: the text the model received. The last sentences of its scene description state the task; a part that
  starts with "Physical laws:", "Physical rules:" or "Timing from the physics simulation" was added after it:
"{prompt}"
"""
ANSWER1 = """Answer with the five checks (1 = pass, 0 = fail) and `notes`: for each failure, the time in seconds and a few
words, e.g. "count: 1.0 s second red cube appears"; for an unsure pass, "unsure (check): ..."."""
SCHEMA1 = {"type": "object", "additionalProperties": False,
           "properties": {**{c: {"type": "integer", "enum": [0, 1]} for c in CHECKS}, "notes": {"type": "string"}},
           "required": CHECKS + ["notes"]}
ROUND2 = """Two graders graded this video with the rubric below and disagree on the check `{check}`.
grader Sol 6.2 said {sol} ({solw}); grader Claude said {claude} ({claudew}).
Sol 6.2 notes: {sol_notes}
Claude notes: {claude_notes}

1. Re-read the definition of `{check}` in the rubric. Two reminders from it:
   - shape includes the robot links and the gripper: if the robot clearly turns into a different robot or its links
     change form, shape fails. Perspective changes when something moves toward the camera do not count.
   - Mark a failure only when it is clearly visible; if it stays unclear after looking closely, the decision is pass.
2. Look again at the frames: `sheet.jpg`, and decode more frames from `generated.mp4` with ffmpeg (into this folder)
   if needed, around the times the notes mention.
3. Read both graders' notes. Decide again on your own: the other grader may be right or wrong.

Answer with `decision` (1 = pass, 0 = fail) for `{check}` and `reason`: the time and what is (or is not) visible,
in one sentence.

RUBRIC
{rubric}"""
SCHEMA2 = {"type": "object", "additionalProperties": False,
           "properties": {"decision": {"type": "integer", "enum": [0, 1]}, "reason": {"type": "string"}},
           "required": ["decision", "reason"]}


def wait_for_memory(min_gb):
    """Wait until at least min_gb GB of memory are available and the memory pressure (avg10) is below 5 %."""
    while True:
        avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20
        pressure = float(open("/proc/pressure/memory").read().split("avg10=")[1].split()[0])
        if avail >= min_gb and pressure < 5:
            return
        print(f"waiting for memory: {avail:.1f} GB available, pressure {pressure}", flush=True)
        time.sleep(30)


def _json(text):
    a, b = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[a:b + 1]) if a >= 0 and b > a else None
    except json.JSONDecodeError:
        return None


def call(grader, text, schema, sheet, mp4, min_gb, timeout=1500):
    """One grading call in a fresh folder holding sheet.jpg and generated.mp4. Returns (answer dict or None, info)."""
    wait_for_memory(min_gb)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"grade_{grader}_") as d:
        shutil.copy(sheet, os.path.join(d, "sheet.jpg")); shutil.copy(mp4, os.path.join(d, "generated.mp4"))
        info = {"model": CLAUDE_MODEL if grader == "claude" else SOL_MODEL}
        if grader == "claude":
            msg = "First read the image file sheet.jpg (the frame sheet) in the current folder. Then grade.\n\n" + text
            cmd = ["claude", "-p", msg, "--model", CLAUDE_MODEL, "--output-format", "json",
                   "--json-schema", json.dumps(schema),
                   "--system-prompt", "You are a careful grader of the physical correctness of robot videos.",
                   "--setting-sources", "project", "--no-session-persistence", "--strict-mcp-config",
                   "--disable-slash-commands", "--tools", "Read,Bash",
                   "--allowedTools", "Read", "Bash(ffmpeg:*)", "Bash(ffprobe:*)", "Bash(ls:*)", "Bash(mkdir:*)"]
        else:
            sch, out = os.path.join(d, "schema.json"), os.path.join(d, "out.json")
            json.dump(schema, open(sch, "w"))
            cmd = ["codex", "exec", "-i", os.path.join(d, "sheet.jpg"), "--ignore-user-config", "-m", SOL_MODEL,
                   "-c", f"model_reasoning_effort={SOL_EFFORT}", "-s", "workspace-write", "--skip-git-repo-check",
                   "--ephemeral", "-C", d, "--output-schema", sch, "-o", out, "--",
                   "The frame sheet sheet.jpg is attached and is in the current folder.\n\n" + text]
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, cwd=d)
            info["error"] = "" if p.returncode == 0 else (p.stderr or p.stdout)[-400:]
            if grader == "claude":
                res = json.loads(p.stdout) if p.stdout.strip() else {}
                info["cost_usd"] = res.get("total_cost_usd")
                ans = res.get("structured_output") or _json(res.get("result") or "")
                if res.get("is_error"):
                    info["error"] = info["error"] or str(res.get("result"))[-400:]
            else:
                ans = _json(open(out).read()) if os.path.exists(out) else None
        except subprocess.TimeoutExpired:
            ans, info["error"] = None, f"timeout after {timeout} s"
        except json.JSONDecodeError as e:
            ans, info["error"] = None, f"bad json: {e}"
    info["seconds"] = round(time.time() - t0, 1)
    return ans, info


def valid1(ans):
    """The five grades and the notes, or None if the answer is incomplete."""
    try:
        g = {c: int(ans[c]) for c in CHECKS}
        if not all(v in (0, 1) for v in g.values()) or not isinstance(ans.get("notes"), str):
            return None
        return {**g, "notes": ans["notes"]}
    except (KeyError, TypeError, ValueError):
        return None


def valid2(ans):
    try:
        return ans if int(ans["decision"]) in (0, 1) and isinstance(ans.get("reason"), str) else None
    except (KeyError, TypeError, ValueError):
        return None


def run_jobs(jobs, cache_path, workers, min_gb):
    """jobs: {key: (grader, text, schema, sheet, mp4, validator)}; answers cached as JSON lines (resumable)."""
    done = {}
    if os.path.exists(cache_path):
        for l in open(cache_path):
            x = json.loads(l)
            if x.get("answer") is not None:
                done[x["key"]] = x
    todo = [k for k in jobs if k not in done]
    print(f"{len(done)} cached, {len(todo)} to grade", flush=True)

    def one(k):
        grader, text, schema, sheet, mp4, ok = jobs[k]
        for attempt in range(3):
            ans, info = call(grader, text, schema, sheet, mp4, min_gb)
            ans = ok(ans) if ans else None
            if ans is not None:
                break
            print(f"  retry {k}: {info.get('error', '')[:200]}", flush=True)
        rec = {"key": k, "answer": ans, **info}
        with open(cache_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {k}: {'ok' if ans else 'FAILED'} {info['seconds']} s", flush=True)
        return k, rec

    with ThreadPoolExecutor(workers) as ex:
        for k, rec in ex.map(one, todo):
            done[k] = rec
    return done


def round1(a):
    G = a.grading_dir
    vids = rd(os.path.join(G, "videos.csv"))
    body = rubric_body()
    for grader in (GRADERS if a.grader == "both" else (a.grader,)):
        jobs = {}
        for v in vids:
            text = body.replace("{inputs}", INPUTS.format(prompt=v["prompt"])) + "\n\n" + ANSWER1
            jobs[v["id"]] = (grader, text, SCHEMA1, os.path.join(G, v["sheet"]), video_path(G, v["wan_mp4"]), valid1)
        done = run_jobs(jobs, os.path.join(G, f"raw_round1_{grader}.jsonl"), a.workers, a.min_available_memory_gb)
        if all(v["id"] in done and done[v["id"]]["answer"] for v in vids):
            with open(os.path.join(G, f"grades_{grader}.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["id"] + CHECKS + ["notes"])
                for v in vids:
                    x = done[v["id"]]["answer"]
                    w.writerow([v["id"]] + [x[c] for c in CHECKS] + [x["notes"]])
            print(f"wrote grades_{grader}.csv")


def load_grades(G, grader, order):
    rows = rd(os.path.join(G, f"grades_{grader}.csv"))
    assert [r["id"] for r in rows] == order, f"{grader}: ids or order differ from videos.csv"
    return {r["id"]: r for r in rows}


def compare(a):
    G = a.grading_dir
    order = [r["id"] for r in rd(os.path.join(G, "videos.csv"))]
    s, c = load_grades(G, "sol", order), load_grades(G, "claude", order)
    n, dis = len(order), []
    print(f"{a.condition}: {'check':8s} {'Sol pass %':>10s} {'Claude pass %':>14s} {'agree %':>8s}")
    for k in CHECKS:
        ps = sum(s[i][k] == "1" for i in order); pc = sum(c[i][k] == "1" for i in order)
        ag = sum(s[i][k] == c[i][k] for i in order)
        print(f"{'':{len(a.condition)+2}s}{k:8s} {100*ps/n:10.0f} {100*pc/n:14.0f} {100*ag/n:8.0f}")
        dis += [{"id": i, "check": k, "sol": s[i][k], "claude": c[i][k], "sol_notes": s[i]["notes"],
                 "claude_notes": c[i]["notes"]} for i in order if s[i][k] != c[i][k]]
    dis.sort(key=lambda x: (order.index(x["id"]), CHECKS.index(x["check"])))
    tot = n * len(CHECKS)
    print(f"overall agreement {100*(tot-len(dis))/tot:.1f}% ({tot-len(dis)}/{tot}); disagreements: {len(dis)}")
    with open(os.path.join(G, "disagreements.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "check", "sol", "claude", "sol_notes", "claude_notes"])
        w.writeheader(); w.writerows(dis)


def round2(a):
    G = a.grading_dir
    vids = {r["id"]: r for r in rd(os.path.join(G, "videos.csv"))}
    dis = rd(os.path.join(G, "disagreements.csv"))
    body = rubric_body().replace("{inputs}", "")
    pf = {"1": "pass", "0": "fail"}
    for grader in (GRADERS if a.grader == "both" else (a.grader,)):
        jobs = {}
        for x in dis:
            v = vids[x["id"]]
            text = ROUND2.format(check=x["check"], sol=x["sol"], solw=pf[x["sol"]], claude=x["claude"],
                                 claudew=pf[x["claude"]], sol_notes=x["sol_notes"] or "(none)",
                                 claude_notes=x["claude_notes"] or "(none)", rubric=body)
            text += "\n\n" + INPUTS.format(prompt=v["prompt"])
            jobs[f"{x['id']}|{x['check']}"] = (grader, text, SCHEMA2, os.path.join(G, v["sheet"]),
                                               video_path(G, v["wan_mp4"]), valid2)
        done = run_jobs(jobs, os.path.join(G, f"raw_round2_{grader}.jsonl"), a.workers, a.min_available_memory_gb)
        if all(k in done for k in jobs):
            with open(os.path.join(G, f"round2_{grader}.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["id", "check", "decision", "reason"])
                for x in dis:
                    y = done[f"{x['id']}|{x['check']}"]["answer"]
                    w.writerow([x["id"], x["check"], y["decision"], y["reason"]])
            print(f"wrote round2_{grader}.csv")


def open_items(G):
    dis = rd(os.path.join(G, "disagreements.csv"))
    r2 = {g: rd(os.path.join(G, f"round2_{g}.csv")) for g in GRADERS}
    for g in GRADERS:
        assert [(x["id"], x["check"]) for x in r2[g]] == [(x["id"], x["check"]) for x in dis], g
    return [(x, s, c) for x, s, c in zip(dis, r2["sol"], r2["claude"]) if s["decision"] != c["decision"]]


def strips(a):
    """Generated frame (top) and simulated frame (bottom) at t = 0 and the times both round-2 reasons cite."""
    G = a.grading_dir
    out = os.path.join(G, "adjudication_strips"); os.makedirs(out, exist_ok=True)
    vids = {r["id"]: r for r in rd(os.path.join(G, "videos.csv"))}
    cache = {}
    items = open_items(G)
    for k, (x, s, c) in enumerate(items, 1):
        ts = {0.0, 5.0} if x["check"] == "task" else {0.0}
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*s\b", s["reason"] + " " + c["reason"]):
            t0 = float(m.group(1)); t1 = float(m.group(2)) if m.group(2) else t0
            ts |= {t0, t1, round((t0 + t1) / 2 * 8) / 8}
        ts = sorted(t for t in ts if 0 <= t <= 5)
        if len(ts) > 6:
            ts = [ts[0]] + [ts[i] for i in np.linspace(1, len(ts) - 1, 5).round().astype(int)]
        v = vids[x["id"]]
        wan_mp4, sim_mp4 = video_path(G, v["wan_mp4"]), video_path(G, v["sim_mp4"])
        for p in (wan_mp4, sim_mp4):
            if p not in cache:
                cache[p] = read_video(p)
        wan, sim = cache[wan_mp4], cache[sim_mp4]
        cw, ch = 416, 240
        font = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 17)
        head = [(f"[{k}] {x['id']}   check = {x['check']}   Sol round 2 = {s['decision']}   "
                 f"Claude round 2 = {c['decision']}   (1 = pass, 0 = fail)", "blue")]
        wid = max(60, int(cw * len(ts) / 9))
        head += [(l, "black") for l in textwrap.wrap("Sol: " + s["reason"], wid)]
        head += [(l, "black") for l in textwrap.wrap("Claude: " + c["reason"], wid)]
        top = 8 + 22 * len(head)
        W = Image.new("RGB", (cw * len(ts), top + 2 * (ch + 24)), "white"); d = ImageDraw.Draw(W)
        for j, (l, col) in enumerate(head):
            d.text((6, 4 + 22 * j), l, fill=col, font=font)
        for j, t in enumerate(ts):
            fi = min(120, round(t * 24))
            for row, (lab, vid, col) in enumerate((("GENERATED", wan, "black"), ("SIMULATION", sim, "red"))):
                X, Y = j * cw, top + row * (ch + 24)
                W.paste(Image.fromarray(vid[fi]).resize((cw, ch)), (X, Y + 24))
                d.text((X + 4, Y + 2), f"{lab} t = {t:.2f} s", fill=col, font=font)
        W.save(os.path.join(out, f"{k:02d}_{x['check']}_{x['id'][:60]}.jpg"), quality=88)
    print(a.condition, len(items), "open decisions ->", out)


def consensus(a):
    G = a.grading_dir
    order = [r["id"] for r in rd(os.path.join(G, "videos.csv"))]
    s, c = load_grades(G, "sol", order), load_grades(G, "claude", order)
    out = {i: {"id": i} for i in order}
    src = {"round 1": 0, "round 2": 0, "adjudicated": 0}
    for i in order:
        for k in CHECKS:
            if s[i][k] == c[i][k]:
                out[i][k] = s[i][k]; src["round 1"] += 1
    adjp = os.path.join(G, "adjudication.csv")
    adj = {(x["id"], x["check"]): x for x in rd(adjp)} if os.path.exists(adjp) else {}
    dis = rd(os.path.join(G, "disagreements.csv"))
    r2 = {g: rd(os.path.join(G, f"round2_{g}.csv")) for g in GRADERS}
    left = []
    for x, ys, yc in zip(dis, r2["sol"], r2["claude"]):
        key = (x["id"], x["check"])
        if ys["decision"] == yc["decision"]:
            out[x["id"]][x["check"]] = ys["decision"]; src["round 2"] += 1
        elif key in adj:
            out[x["id"]][x["check"]] = adj[key]["decision"].strip(); src["adjudicated"] += 1
        else:
            left.append(key)
    if left:
        sys.exit(f"{len(left)} decisions still open (need adjudication.csv): {left[:5]}")
    hp = os.path.join(G, "human_review.csv")
    for x in (rd(hp) if os.path.exists(hp) else []):
        out[x["id"]][x["check"]] = x["decision"].strip()
    with open(os.path.join(G, "consensus.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + CHECKS)
        w.writeheader(); w.writerows(out[i] for i in order)
    n = len(order)
    print(a.condition, "decided by:", src, "| consensus pass %:",
          {k: round(100 * sum(out[i][k] == "1" for i in order) / n) for k in CHECKS})


def videos(a):
    """Side-by-side video (simulation | generated) for every video with a disagreement, with a text band below:
    each disputed check with the round-1 and round-2 answers of both graders and the final decision."""
    G = a.grading_dir
    out = os.path.join(G, "disagreement_videos"); os.makedirs(out, exist_ok=True)
    vids = {r["id"]: r for r in rd(os.path.join(G, "videos.csv"))}
    order = list(vids)
    cons = {r["id"]: r for r in rd(os.path.join(G, "consensus.csv"))}
    dis = rd(os.path.join(G, "disagreements.csv"))
    r2 = {g: rd(os.path.join(G, f"round2_{g}.csv")) for g in GRADERS}
    adjp = os.path.join(G, "adjudication.csv")
    adj = {(x["id"], x["check"]): x for x in rd(adjp)} if os.path.exists(adjp) else {}
    PF = {"1": "pass", "0": "fail"}
    rows, by_id = [], {}
    for x, ys, yc in zip(dis, r2["sol"], r2["claude"]):
        key = (x["id"], x["check"])
        by = "round 2" if ys["decision"] == yc["decision"] else "adjudicated"
        r = {"id": x["id"], "check": x["check"], "sol_r1": x["sol"], "claude_r1": x["claude"],
             "sol_r2": ys["decision"], "claude_r2": yc["decision"], "final": cons[x["id"]][x["check"]],
             "decided_by": by, "adjudication_reason": adj[key]["reason"] if key in adj else "",
             "sol_r2_reason": ys["reason"], "claude_r2_reason": yc["reason"]}
        by_id.setdefault(x["id"], []).append(r)
    ids = sorted(by_id, key=order.index)
    FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
    BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    wrap = lambda t: textwrap.wrap(t, 150, subsequent_indent="      ")
    with tempfile.TemporaryDirectory() as tmp:
        clock = os.path.join(tmp, "clock.txt")
        open(clock, "w").write("t = %{eif:n/24:d}.%{eif:mod(n,24)*100/24:d:2} s")
        for n, i in enumerate(ids, 1):
            tag = "adjudicated" if any(r["decided_by"] == "adjudicated" for r in by_id[i]) else "round2"
            name = f"{n:02d}_{tag}_{i}.mp4"
            lines = []
            for r in by_id[i]:
                r["file"] = name
                lines += [f"[{r['check'].upper()}]  round 1: Sol {PF[r['sol_r1']]}, Claude {PF[r['claude_r1']]}"]
                lines += wrap(f"Sol round 2: {PF[r['sol_r2']]}. {r['sol_r2_reason']}")
                lines += wrap(f"Claude round 2: {PF[r['claude_r2']]}. {r['claude_r2_reason']}")
                fin = f"Final: {PF[r['final']].upper()} ({r['decided_by']})."
                lines += wrap(fin + (" " + r["adjudication_reason"] if r["adjudication_reason"] else ""))
                rows.append(r)
            band = os.path.join(tmp, f"band{n}.txt")
            open(band, "w").write("\n".join(lines).replace(" %", " percent").replace("%", " percent"))
            bh = 20 + 34 * len(lines); bh += bh % 2
            fg = (f"[0:v][1:v]hstack=inputs=2,pad=iw:ih+{bh}:0:0:black,"
                  f"drawtext=fontfile={BOLD}:text='simulation':x=12:y=10:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6,"
                  f"drawtext=fontfile={BOLD}:text='Wan2.2-TI2V-5B ({a.condition})':x=844:y=10:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6,"
                  f"drawtext=fontfile={BOLD}:textfile={clock}:x=w-tw-12:y=10:fontsize=26:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=6,"
                  f"drawtext=fontfile={FONT}:textfile={band}:x=12:y=490:fontsize=19:fontcolor=white:line_spacing=7")
            v = vids[i]
            subprocess.run(["nice", "-n", "10", "ffmpeg", "-y", "-loglevel", "error", "-i", video_path(G, v["sim_mp4"]),
                            "-i", video_path(G, v["wan_mp4"]), "-filter_complex", fg, "-an", "-c:v", "libx264",
                            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", os.path.join(out, name)],
                           check=True)
    keys = ["file", "id", "check", "sol_r1", "claude_r1", "sol_r2", "claude_r2", "final", "decided_by",
            "adjudication_reason", "sol_r2_reason", "claude_r2_reason"]
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(a.condition, len(ids), "videos,", len(rows), "disputed decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "round1", "compare", "round2", "strips", "consensus", "videos"])
    p.add_argument("--grading-dir", required=True, help="grading folder of one set of videos (created by prepare)")
    p.add_argument("--condition", default="", help="key of the prompt in --prompts (default: the name of the "
                   "grading folder); also used in printed lines and in the label of the side-by-side videos")
    p.add_argument("--generated", default="", help="prepare: folder with <id>_wan.mp4")
    p.add_argument("--simulated", default="", help="prepare: folder with the simulated test videos <id>.mp4")
    p.add_argument("--prompts", default="", help="prepare: JSON file {id: {condition: prompt}}")
    p.add_argument("--test-list", default=TEST_LIST, help="prepare: CSV with the columns id and group, in the "
                   "order of grading (default: the midway list ../grading/videos.csv)")
    p.add_argument("--grader", default="both", choices=["both", "claude", "sol"])
    p.add_argument("--workers", type=int, default=3, help="grader calls at the same time, per grader")
    p.add_argument("--min-available-memory-gb", type=float, default=18.0,
                   help="before each grader call, wait until this much memory is available (GB) and the memory "
                        "pressure (avg10 in /proc/pressure/memory) is below 5 %%")
    a = p.parse_args()
    a.condition = a.condition or os.path.basename(os.path.normpath(a.grading_dir))
    globals()[a.step](a)
