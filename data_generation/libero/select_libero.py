"""Choose LIBERO tasks and demos for the full run (and a task holdout), from events_stats.py results.

A demo is usable when
  (1) time: duration <= 5.0 s (the clip is padded at the start), or the clip of the last 5 s starts at least 0.5 s
      before the first gripper contact and the first object/joint motion (measured clean-cut rule), and
  (2) claims: every structured claim of its task (libero_prompts.task_claims) holds over the episode.
A demo needing padding (duration <= 5 s) is usable only if the robot is still at its first settled state (largest
joint speed <= 0.1 rad/s, simclip v2 rule; start_speed.py). A task is eligible with >= --min_demos usable demos;
demos per task: the smallest common cap that reaches --total demos. Holdout: HOLDOUT tasks from different scene families, each
family keeping >= 1 training task (task holdout, not scene holdout); never rendered for training.
Training tasks: one per family first (the task with most usable demos), then round-robin over families;
per task the DEMOS usable demos closest to 5.0 s.

Usage: python select_libero.py [--tasks 42 --demos 25 --holdout 4 --seed 0]
Writes ~/sim_video/data/libero/selection.json and jobs_full.json (2 cameras per demo).
"""
import argparse
import glob
import json
import os
import random

import libero_common as lc
import libero_prompts as lp

BDDL_ROOT = os.path.join(lc.HOME, "sim_video/third_party/LIBERO-master/libero/libero/bddl_files")
CLIP_S = 5.0
MARGIN_S = 0.5
CAMERAS = ("threequarter", "agentview")


def family_of(rel):
    suite = rel.split("/")[0]
    return lc.scene_family(rel) if suite == "libero_90" else suite


ROBOT_SPEED_TOL = 0.1  # simclip v2: a padded clip may not freeze a robot joint moving faster than this (rad/s)


def usable_time(d, start_speed):
    if d["duration_s"] < CLIP_S - 1e-9:  # needs padding: the arm must be still at the (settled) first state
        return start_speed <= ROBOT_SPEED_TOL
    start = d["duration_s"] - CLIP_S
    if start <= 1e-9:  # exactly 5 s: no padding, nothing cut
        return True
    return all(d[k] is None or d[k] >= start + MARGIN_S for k in ("first_contact_s", "first_motion_s"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=42)
    p.add_argument("--demos", type=int, default=25)
    p.add_argument("--holdout", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total", type=int, default=1050, help="demos over all training tasks")
    p.add_argument("--min_demos", type=int, default=15, help="eligible: at least this many usable demos")
    p.add_argument("--swap", default="", help="OLD=NEW,... replace training task OLD (file) by eligible task NEW after "
                   "the selection; NEW gets min(its usable demos, OLD's allocation) demos (e.g. when every clip of OLD "
                   "fails a check)")
    a = p.parse_args()
    speeds = json.load(open(os.path.join(lc.DATA_ROOT, "start_speed.json")))
    tasks = {}
    for fn in sorted(glob.glob(os.path.join(lc.DATA_ROOT, "events", "*.json"))):
        r = json.load(open(fn))
        rel = r["file"]
        if rel.startswith("libero_10/"):
            continue
        suite, name = rel.split("/")
        goal = lp.bddl_goal(os.path.join(BDDL_ROOT, suite, name.replace("_demo.hdf5", ".bddl")))
        claims = lp.task_claims(goal, r["instruction"], r["demos"])
        rows = []
        for k, d in r["demos"].items():
            t_ok = usable_time(d, speeds[rel][k]) and d.get("settled", True)
            c_ok = all(lp.claim_holds(c, d) for c in claims)
            rows.append((k, d["duration_s"], t_ok, c_ok))
        usable = sorted([(abs(dur - CLIP_S), int(k.split("_")[1]), k, dur) for k, dur, t, c in rows if t and c])
        tasks[rel] = {"family": family_of(rel), "instruction": r["instruction"], "goal": goal, "claims": claims,
                      "n_demos": len(rows), "n_time_ok": sum(t for _, _, t, _ in rows),
                      "n_claims_ok": sum(c for _, _, _, c in rows), "usable": [(k, dur) for _, _, k, dur in usable]}
    elig = {rel: t for rel, t in tasks.items() if len(t["usable"]) >= a.min_demos}
    fams = sorted({t["family"] for t in elig.values()})
    by_fam = {f: sorted([rel for rel, t in elig.items() if t["family"] == f], key=lambda r: -len(elig[r]["usable"]))
              for f in fams}
    print(f"{len(tasks)} tasks with events, {len(elig)} eligible (>= {a.min_demos} usable demos) in {len(fams)} "
          f"families")
    # holdout: different families with >= 2 eligible tasks (prefer >= 3), seeded
    rng = random.Random(a.seed)
    cand = [f for f in fams if len(by_fam[f]) >= 3] or [f for f in fams if len(by_fam[f]) >= 2]
    if len(cand) < a.holdout:
        cand += [f for f in fams if len(by_fam[f]) == 2 and f not in cand]
    hold_fams = rng.sample(sorted(cand), a.holdout)
    holdout = [rng.choice(by_fam[f][1:]) for f in hold_fams]  # never the family's task with most usable demos
    pool = {f: [r for r in by_fam[f] if r not in holdout] for f in fams}
    train = []
    rnd = 0
    while len(train) < a.tasks and any(len(pool[f]) > rnd for f in fams):
        for f in sorted(fams, key=lambda f: -len(elig[pool[f][0]]["usable"]) if pool[f] else 0):
            if len(pool[f]) > rnd and len(train) < a.tasks:
                train.append(pool[f][rnd])
        rnd += 1
    # demos per task: n_i = min(usable_i, L) with the smallest common cap L that reaches --total, then the excess is
    # removed one by one from the tasks with the most demos
    nu = {rel: len(elig[rel]["usable"]) for rel in train}
    cap = next(L for L in range(1, 51) if sum(min(n, L) for n in nu.values()) >= a.total) \
        if sum(nu.values()) >= a.total else 50
    alloc = {rel: min(n, cap) for rel, n in nu.items()}
    while sum(alloc.values()) > a.total:
        alloc[max(alloc, key=lambda r: (alloc[r], r))] -= 1
    print(f"per-task cap {cap}; demos {sum(alloc.values())}; tasks below cap: "
          f"{sorted((alloc[r], r.split('/')[1][:50]) for r in train if alloc[r] < cap)}")
    swaps = [x.split("=") for x in a.swap.split(",") if x]
    for old, new in swaps:
        if old not in train or new not in elig or new in train or new in holdout:
            raise ValueError(f"cannot swap {old} -> {new}")
        train[train.index(old)] = new
        alloc[new] = min(len(elig[new]["usable"]), alloc.pop(old))
        print(f"swap: {old} -> {new} ({alloc[new]} demos)")
    sel = {"rule": {"clip_s": CLIP_S, "margin_s": MARGIN_S, "cap": cap, "total": a.total, "seed": a.seed,
                    "swaps": swaps,
                    "min_demos": a.min_demos, "robot_speed_tol": ROBOT_SPEED_TOL},
           "train": [], "holdout": [], "not_selected": {}}
    jobs = []
    for rel in train:
        t = elig[rel]
        n = alloc[rel]
        demos = [k for k, _ in t["usable"][:n]]
        sel["train"].append({"file": rel, "family": t["family"], "instruction": t["instruction"], "goal": t["goal"],
                             "claims": t["claims"], "demos": demos,
                             "durations": [d for _, d in t["usable"][:n]], "n_usable": len(t["usable"]),
                             "spare_demos": [k for k, _ in t["usable"][n:]]})
        jobs += [{"file": rel, "demo": k, "camera": c} for k in demos for c in CAMERAS]
    for rel in holdout:
        t = elig[rel]
        sel["holdout"].append({"file": rel, "family": t["family"], "instruction": t["instruction"], "goal": t["goal"],
                               "claims": t["claims"], "n_usable": len(t["usable"]),
                               "usable_demos": [k for k, _ in t["usable"]]})
    for rel, t in tasks.items():
        if rel not in train and rel not in holdout:
            sel["not_selected"][rel] = {"n_usable": len(t["usable"]), "n_time_ok": t["n_time_ok"],
                                        "n_claims_ok": t["n_claims_ok"]}
    json.dump(sel, open(os.path.join(lc.DATA_ROOT, "selection.json"), "w"), indent=1)
    json.dump(jobs, open(os.path.join(lc.DATA_ROOT, "jobs_full.json"), "w"), indent=0)
    tf = sorted({elig[r]["family"] for r in train})
    print(f"train: {len(train)} tasks, {len(tf)} families, {sum(len(s['demos']) for s in sel['train'])} demos, "
          f"{len(jobs)} clips; holdout: {[(s['family'], s['file'].split('/')[1][:60]) for s in sel['holdout']]}")
    for rel, t in sorted(tasks.items(), key=lambda x: (x[1]["family"], x[0])):
        tag = "TRAIN" if rel in train else "HOLD " if rel in holdout else "  -  "
        print(f"{tag} {t['family']:20s} usable {len(t['usable']):2d} (time {t['n_time_ok']:2d}, claims "
              f"{t['n_claims_ok']:2d})  {rel.split('/')[1][:75]}")


if __name__ == "__main__":
    main()
