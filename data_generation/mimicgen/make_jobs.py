"""Write the job lists of the full MimicGen run (checks that every demo exists).

Main list (jobs_full.json), every demo with both cameras, split "train":
    Stack: 525 demos = 263 from core/stack_d0 + 262 from core/stack_d1, evenly spread over indices 0-899
    9 other tasks: 42 demos each from core/<task>_d0, evenly spread over indices 0-899
Spare list (jobs_spares.json): demos not in the main list, evenly spread over 0-899 (40 for Stack, 10 per other
task), used to replace a demo whose clip is rejected after viewing. Demos 900-999 are never used (validation).

Usage: python make_jobs.py [--out_dir .]
"""
import argparse
import json
import os

import h5py
import numpy as np

DATA = os.path.expanduser("~/sim_video/data/mimicgen/core")
TASKS = ["stack_three", "square", "threading", "coffee", "coffee_preparation", "three_piece_assembly",
         "hammer_cleanup", "mug_cleanup", "kitchen"]
CAMERAS = ["threequarter", "agentview"]
MAX_INDEX = 899


def spread(n, lo=0, hi=MAX_INDEX, exclude=()):
    pool = np.array([i for i in range(lo, hi + 1) if i not in set(exclude)])
    idx = np.unique(np.round(np.linspace(0, len(pool) - 1, n)).astype(int))
    assert len(idx) == n
    return [int(pool[i]) for i in idx]


def jobs_for(task, file, indices):
    with h5py.File(os.path.join(DATA, f"{task}_{file}.hdf5"), "r") as f:
        missing = [i for i in indices if f"demo_{i}" not in f["data"]]
    assert not missing, (task, file, missing[:5])
    return [{"task": task, "file": file, "demo": f"demo_{i}", "camera": cam, "split": "train",
             "episode_key": f"mimicgen/{task}_{file}/demo_{i}"} for i in indices for cam in CAMERAS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=".")
    a = p.parse_args()
    main_jobs, spares = [], []
    plan = [("stack", "d0", 263, 20), ("stack", "d1", 262, 20)] + [(t, "d0", 42, 10) for t in TASKS]
    for task, file, n, n_spare in plan:
        idx = spread(n)
        assert max(idx) <= MAX_INDEX
        main_jobs += jobs_for(task, file, idx)
        spares += jobs_for(task, file, spread(n_spare, exclude=idx))
    keys = [(j["task"], j["file"], j["demo"], j["camera"]) for j in main_jobs + spares]
    assert len(keys) == len(set(keys)), "duplicate job"
    for name, jobs in (("jobs_full.json", main_jobs), ("jobs_spares.json", spares)):
        with open(os.path.join(a.out_dir, name), "w") as fh:
            json.dump(jobs, fh, indent=0)
    count = {}
    for j in main_jobs:
        count[(j["task"], j["file"])] = count.get((j["task"], j["file"]), 0) + 1
    print("main clips:", len(main_jobs), "episodes:", len({j["episode_key"] for j in main_jobs}),
          "spare clips:", len(spares))
    for k, v in count.items():
        print("  ", k, v // len(CAMERAS), "demos x", len(CAMERAS), "cameras")


if __name__ == "__main__":
    main()
