"""Select the scripted ALOHA episodes to render (no rendering here). Runs in ~/sim_video/.venv.

For each recorded episode (record_act_mj233.py, MuJoCo 2.3.3): use the joint-space replay states `qpos` (ACT's
recorded episode); require ACT success and our end-state success of the replay, and the window rule of
render_aloha_scripted.py (events from MuJoCo contacts of the recorded states). The first `--use` passing episodes
(by index) are marked "use", the rest "spare". Writes <dir>/<task>_selection.json and prints a summary.

Usage: ~/sim_video/.venv/bin/python select_scripted.py --task insertion --use 63
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aloha_sim as A  # noqa: E402
import render_aloha_scripted as R  # noqa: E402

DIR = os.path.expanduser("~/sim_video/data/aloha/scripted_mj233")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(A.TASKS), required=True)
    p.add_argument("--use", type=int, default=63)
    a = p.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(DIR, a.task, "episode_*.hdf5"))):
        ep = A.load_episode(path)
        e = int(os.path.basename(path)[8:11])
        row = {"episode": e, "seed": int(ep["seed"]), "object_start_xy": np.round(ep["object_start"][:2], 4).tolist(),
               "act_success": bool(ep["success"]), "end_success": bool(ep["end_success"]),
               "ee_end_success": bool(ep["ee_end_success"]), "states": "qpos (joint-space replay)"}
        if a.task == "insertion":
            row["socket_start_xy"] = np.round(ep["object_start"][7:9], 4).tolist()
        end_s = None
        if ep["success"] and ep["end_success"]:
            flags = R.contact_events(ep["xml"], ep["qpos"], a.task)
            end_s, ev = R.choose_window(flags, a.task, len(ep["qpos"]))
            row["events"] = ev
        row["end_s"] = end_s
        row["status"] = "fail" if end_s is None else "pass"
        rows.append(row)
    passing = [r for r in rows if r["status"] == "pass"]
    for i, r in enumerate(passing):
        r["status"] = "use" if i < a.use else "spare"
    out = os.path.join(DIR, f"{a.task}_selection.json")
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
    xy = np.array([r["object_start_xy"] for r in passing])
    print(f"{a.task}: {len(rows)} recorded, ACT success {sum(r['act_success'] for r in rows)}, end-state success "
          f"replay {sum(r['end_success'] for r in rows)} / ee {sum(r['ee_end_success'] for r in rows)}, "
          f"window ok {len(passing)} -> use {min(a.use, len(passing))}, spare {max(0, len(passing) - a.use)}")
    if len(xy):
        print(f"  start x,y of passing episodes: x {xy[:, 0].min():.3f}..{xy[:, 0].max():.3f}, "
              f"y {xy[:, 1].min():.3f}..{xy[:, 1].max():.3f}; window starts "
              f"{min(r['events']['window_start_s'] for r in passing):.2f}..{max(r['events']['window_start_s'] for r in passing):.2f} s")
    print("  ->", out)


if __name__ == "__main__":
    main()
