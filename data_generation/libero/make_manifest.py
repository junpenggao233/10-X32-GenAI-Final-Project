"""Write ~/sim_video/data/train_v1/manifest_libero.jsonl (schema v2) from the render logs and the visual reviews.

Inputs:
    ~/sim_video/data/libero/<log>_*.jsonl  render_libero.py records; the last ok record per id wins
    ~/sim_video/data/libero/reviews.json   {id: {"result": "pass"|"fail", "reviewer": "libero-agent", "note": ...}}
                                           written only for clips actually viewed
    --keep JOBS.json                       optional: only ids of these jobs are written (e.g. the final selection)
The manifest is rewritten completely on every run. Clips with a failed visual review are left out (listed).

Usage: python make_manifest.py [--log render_v2,render_v2r] [--keep jobs_final.json]
"""
import argparse
import glob
import json
import os

import libero_common as lc
import render_libero as rl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="render_v2", help="comma-separated log names")
    p.add_argument("--keep", default=None)
    a = p.parse_args()
    recs = {}
    paths = [x for lg in a.log.split(",") for x in sorted(glob.glob(os.path.join(lc.DATA_ROOT, f"{lg}_*.jsonl")))]
    for path in paths:
        for l in open(path):
            r = json.loads(l)
            if r["ok"]:
                recs[r["id"]] = r
    keep = None
    if a.keep:
        keep = {rl.clip_id(j["file"], j["demo"], j["camera"]) for j in json.load(open(a.keep))}
    rpath = os.path.join(lc.DATA_ROOT, "reviews.json")
    reviews = json.load(open(rpath)) if os.path.exists(rpath) else {}
    lines, failed_review = [], []
    for cid in sorted(recs):
        if keep is not None and cid not in keep:
            continue
        line = dict(recs[cid]["line"])
        rv = reviews.get(cid)
        if rv is not None:
            if rv["result"] != "pass":
                failed_review.append((cid, rv.get("note")))
                continue
            line["visual_review"] = {"result": rv["result"], "reviewer": rv["reviewer"], "note": rv["note"]}
        lines.append(line)
    out = os.path.join(lc.TRAIN_ROOT, "manifest_libero.jsonl")
    with open(out + ".tmp", "w") as fh:
        for l in lines:
            fh.write(json.dumps(l) + "\n")
    os.replace(out + ".tmp", out)
    n_rev = sum(1 for l in lines if l["visual_review"])
    print(f"{out}: {len(lines)} lines ({n_rev} with visual review); left out after failed review: {failed_review}")


if __name__ == "__main__":
    main()
