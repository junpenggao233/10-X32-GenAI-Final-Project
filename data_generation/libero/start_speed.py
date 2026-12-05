"""Largest robot joint speed (rad/s or m/s; forward difference) at the settled first state of every demo, for the
v2 rule "a clip padded at the start may not freeze a moving arm" (simclip v2 ROBOT_SPEED_TOL = 0.1).
Robot joints of LIBERO's Panda are qpos[0:9] (robot0_joint1-7, gripper0_finger_joint1-2), states columns 1..9.
The settled index is the one of events_stats.py (settle_states_dropped). Writes ~/sim_video/data/libero/start_speed.json.
Usage: python start_speed.py
"""
import glob
import json
import os

import h5py
import numpy as np

import libero_common as lc
import render_libero as rl

out = {}
for fn in sorted(glob.glob(os.path.join(lc.DATA_ROOT, "events", "*.json"))):
    ev = json.load(open(fn))
    rel = ev["file"]
    res = {}
    with h5py.File(rl.find_file(rel), "r") as f:
        hz = ev["control_hz"]
        for k, d in ev["demos"].items():
            q = f["data"][k]["states"][:20, 1:10]
            i0 = d["settle_states_dropped"]
            res[k] = round(float(np.abs(q[i0 + 1] - q[i0]).max() * hz), 4)
    out[rel] = res
json.dump(out, open(os.path.join(lc.DATA_ROOT, "start_speed.json"), "w"), indent=0)
allv = np.array([v for r in out.values() for v in r.values()])
print(f"{len(allv)} demos: start speed <= 0.1: {(allv <= 0.1).mean():.2f}; median {np.median(allv):.3f}")
