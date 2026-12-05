"""Review records for the schema-3 LIBERO manifest (check_dataset v3).

--make DIR    plan + images. Per variant (template_id, template_variant): with >= 5 clips, 5 clips for a TEMPLATE
              review (both cameras: 3 of one camera, 2 of the other, lowest demo numbers); with < 5 clips, every clip
              for CLIP reviews. Images DIR/review_XX.png: one row per clip = frames 0, 69, 103, 120 (from the contact
              sheet) with a label (variant, camera, demo, action text); 8 rows per image. DIR/plan.json lists the rows.
--write V     V = {"variants": {"<template_id>|<variant>": {"verdict", "note"}}, "clips": {id: {"verdict", "note"}}}
              (only for clips that were viewed). Writes ~/sim_video/data/train_v1/reviews_libero.jsonl: template
              records (camera_family "all", the 5 viewed ids) and clip records bound to prompt_sha1 + video_sha1.
"""
import argparse
import collections
import importlib.util
import json
import os

import numpy as np
from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
TRAIN = os.path.join(HOME, "sim_video/data/train_v1")
# checker 3.0: the version that built the released LIBERO manifest (3.1 changes the open/close tolerance)
_spec = importlib.util.spec_from_file_location("cd3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checker", "v3_0", "check_dataset.py"))
cd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cd)
CELL_W, CELL_H = 416, 240
COLS = (0, 4, 6, 7)          # sheet cells: frames 0, 69, 103, 120
W, H = 240, 138
ROWS = 8
REVIEWER = "libero-agent"
DATE = "2026-11-19"


def demo_no(l):
    return int(l["libero"]["demo"].split("_")[1])


def load():
    return [json.loads(x) for x in open(os.path.join(TRAIN, "manifest_libero.jsonl"))]


def plan_of(lines):
    groups = collections.defaultdict(list)
    for l in lines:
        groups[(l["template_id"], l["template_variant"])].append(l)
    plan = []
    for key in sorted(groups):
        ls = sorted(groups[key], key=lambda l: (demo_no(l), l["camera"]))
        if len(ls) >= cd.MIN_TEMPLATE_REVIEW_CLIPS:
            by = collections.defaultdict(list)
            for l in ls:
                by[l["camera"]].append(l)
            cams = sorted(by, key=lambda c: -len(by[c]))
            pick = by[cams[0]][:3] + (by[cams[1]][:2] if len(cams) > 1 else [])
            if len(pick) < 5:
                pick += [l for l in ls if l not in pick][:5 - len(pick)]
            mode = "template"
        else:
            pick, mode = ls, "clip"
        plan.append({"key": f"{key[0]}|{key[1]}", "mode": mode, "n_clips": len(ls),
                     "ids": [l["id"] for l in pick], "action_text": ls[0]["action_text"],
                     "unmeasured": ls[0]["unmeasured"],
                     "review_claims": [cd.claim_tag(c) for c in ls[0]["claims"] if c["type"] in cd.REVIEW_CLAIMS]})
    return plan


def make(out):
    os.makedirs(out, exist_ok=True)
    lines = {l["id"]: l for l in load()}
    plan = plan_of(lines.values())
    rows = [(p, cid) for p in plan for cid in p["ids"]]
    index = []
    for k in range(0, len(rows), ROWS):
        ims = []
        for n, (p, cid) in enumerate(rows[k:k + ROWS]):
            l = lines[cid]
            sheet = Image.open(os.path.join(TRAIN, os.path.splitext(l["video"])[0] + "_sheet.png")).convert("RGB")
            row = Image.new("RGB", (W * len(COLS), H + 16), (0, 0, 0))
            for j, c in enumerate(COLS):
                r, cc = divmod(c, 4)
                cell = sheet.crop((cc * CELL_W, r * CELL_H, (cc + 1) * CELL_W, (r + 1) * CELL_H)).resize((W, H))
                row.paste(cell, (j * W, 16))
            lab = f"[{k + n}] {p['key'].split('/')[-1][:46]} | {l['camera'][:5]} {l['libero']['demo']} | " \
                  f"{l['action_text'][14:]}"
            ImageDraw.Draw(row).text((3, 2), lab[:168], fill=(255, 255, 0))
            ims.append(np.asarray(row))
            index.append({"row": k + n, "image": k // ROWS, "id": cid, "key": p["key"]})
        Image.fromarray(np.concatenate(ims, 0)).save(os.path.join(out, f"review_{k // ROWS:02d}.png"))
    json.dump({"plan": plan, "rows": index}, open(os.path.join(out, "plan.json"), "w"), indent=0)
    print(f"{len(plan)} variants ({sum(p['mode'] == 'template' for p in plan)} template, "
          f"{sum(p['mode'] == 'clip' for p in plan)} clip-review), {len(rows)} rows, "
          f"{(len(rows) + ROWS - 1) // ROWS} images in {out}")


def write(verdict_path, plan_path):
    v = json.load(open(verdict_path))
    plan = json.load(open(plan_path))["plan"]
    lines = {l["id"]: l for l in load()}
    recs = []
    for p in plan:
        if p["mode"] == "template":
            vd = v["variants"].get(p["key"])
            if vd is None:
                continue
            tid, var = p["key"].rsplit("|", 1)
            recs.append({"scope": "template", "template_id": tid, "template_variant": var, "camera_family": "all",
                         "reviewed_clip_ids": p["ids"], "reviewer": REVIEWER, "verdict": vd["verdict"],
                         "note": vd["note"], "date": DATE})
        else:
            for cid in p["ids"]:
                vd = v["clips"].get(cid) or v["variants"].get(p["key"])
                if vd is None:
                    continue
                recs.append(cd.clip_review(lines[cid], REVIEWER, vd["verdict"], vd["note"], DATE))
    path = os.path.join(TRAIN, "reviews_libero.jsonl")
    with open(path + ".tmp", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)
    print(f"{path}: {sum(r['scope'] == 'template' for r in recs)} template, {sum(r['scope'] == 'clip' for r in recs)} "
          f"clip reviews")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make")
    ap.add_argument("--write")
    ap.add_argument("--plan", default=os.path.join(HOME, "sim_video/data/libero/review_v3/plan.json"))
    a = ap.parse_args()
    if a.make:
        make(a.make)
    if a.write:
        write(a.write, a.plan)


if __name__ == "__main__":
    main()
