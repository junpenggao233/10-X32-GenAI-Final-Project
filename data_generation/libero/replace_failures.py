"""Replace failed demos by spare demos of the same task (both cameras, so clips stay in camera pairs).

Reads selection.json (train demos + spare_demos in preference order; task swaps included), jobs_full.json (written
by select_libero.py), the render logs (<log>_*.jsonl) and the previous final job list (jobs_final.json, if any). A demo is failed when one of its two
clips has no ok record but a failed one. Writes:
    jobs_final.json      the demos that count (failed demos removed, replacements added)
    jobs_replace.json    jobs still to render (replacement demos, both cameras)
Usage: python replace_failures.py [--log render_v2]
"""
import argparse
import glob
import json
import os

import libero_common as lc

CAMERAS = ("threequarter", "agentview")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="render_v2")
    a = p.parse_args()
    sel = json.load(open(os.path.join(lc.DATA_ROOT, "selection.json")))
    fpath = os.path.join(lc.DATA_ROOT, "jobs_final.json")
    # start from the current selection (task swaps included); keep earlier replacements of tasks still selected
    final = json.load(open(os.path.join(lc.DATA_ROOT, "jobs_full.json")))
    if os.path.exists(fpath):
        sel_files = {t["file"] for t in sel["train"]}
        prev = [j for j in json.load(open(fpath)) if j["file"] in sel_files]
        prev_files = {j["file"] for j in prev}
        final = prev + [j for j in final if j["file"] not in prev_files]
    status = {}  # (file, demo, camera) -> "ok" | error
    for path in [x for lg in a.log.split(",") for x in sorted(glob.glob(os.path.join(lc.DATA_ROOT, f"{lg}_*.jsonl")))]:
        for l in open(path):
            r = json.loads(l)
            k = (r["job"]["file"], r["job"]["demo"], r["job"]["camera"])
            if r["ok"]:
                status[k] = "ok"
            elif status.get(k) != "ok":
                status[k] = r["error"]
    demos = {}
    for j in final:
        demos.setdefault(j["file"], [])
        if j["demo"] not in demos[j["file"]]:
            demos[j["file"]].append(j["demo"])
    tried = {(f, d) for (f, d, c) in status}
    failed, pending, replaced, short = [], [], [], []
    for t in sel["train"]:
        rel = t["file"]
        keep = []
        for d in demos.get(rel, []):
            st = [status.get((rel, d, c)) for c in CAMERAS]
            if any(s not in (None, "ok") for s in st):
                failed.append((rel, d, [s for s in st if s not in (None, "ok")][0][:160]))
            else:
                keep.append(d)
        need = len(demos.get(rel, [])) - len(keep)
        for d in t["spare_demos"]:
            if need == 0:
                break
            if (rel, d) in tried and any(status.get((rel, d, c)) not in (None, "ok") for c in CAMERAS):
                continue  # this spare failed before
            if d in keep:
                continue
            keep.append(d)
            replaced.append((rel, d))
            need -= 1
        if need:
            short.append((rel, need))
        demos[rel] = keep
    final = [{"file": rel, "demo": d, "camera": c} for rel, ds in demos.items() for d in ds for c in CAMERAS]
    pending = [j for j in final if status.get((j["file"], j["demo"], j["camera"])) != "ok"]
    json.dump(final, open(fpath, "w"), indent=0)
    json.dump(pending, open(os.path.join(lc.DATA_ROOT, "jobs_replace.json"), "w"), indent=0)
    print(f"failed demos {len(failed)}, replacements {len(replaced)}, tasks short of spares {short}; "
          f"final {len(final)} clips, to render {len(pending)}")
    for f in failed[:40]:
        print("  failed", f[0].split("/")[1][:50], f[1], f[2])


if __name__ == "__main__":
    main()
