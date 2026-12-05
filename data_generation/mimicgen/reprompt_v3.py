"""Rewrite manifest_mimicgen.jsonl in schema 3 (check_dataset v3) from the existing clips; nothing is re-rendered.

For every line of the current manifest: load ID.json (+ body positions from the recorded states), run the v3
template (mimicgen_prompts_v3), fill `unmeasured` with the items that no claim covers (union over the prompts of both
cameras, so a variant has one list), and build the line with check_dataset_v3.make_line. Lines with problems are
written to a separate file and reported; they are not put in the manifest.

Usage: python reprompt_v3.py --src manifest_v2.jsonl [--root ~/sim_video/data/train_v1]
                   [--out manifest_mimicgen.jsonl] [--rejected parts/rejected_v3.jsonl] [--dry_run]
"""
import argparse
import collections
import json
import os
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimicgen_clips as mc  # noqa: E402  (simclip v2: body positions, scene texts)
import mimicgen_prompts_v3 as P3  # noqa: E402

C = P3.C
KEEP = ("file", "demo", "hdf5", "episode_s", "window_rule")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--root", default="~/sim_video/data/train_v1")
    p.add_argument("--out", default="manifest_mimicgen.jsonl")
    p.add_argument("--rejected", default=os.path.join(mc.HERE, "parts", "rejected_v3.jsonl"))
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    root = os.path.expanduser(a.root)
    with open(os.path.expanduser(a.src)) as fh:
        src = [json.loads(l) for l in fh if l.strip()]
    src.sort(key=lambda l: (l["source"], l["task"], l["file"], int(l["demo"].split("_")[1]), l["camera"]))
    cache, out, rejected = {}, [], []
    stats = collections.Counter()
    for l in src:
        key = (l["hdf5"], l["demo"])
        if key not in cache:
            cache.clear()
            with h5py.File(os.path.join(mc.DATA, l["hdf5"]), "r") as f:
                xml = f["data"][l["demo"]].attrs["model_file"]
                states = f["data"][l["demo"]]["states"][:]
                hz = mc.simclip.control_hz_from_env_args(f["data"].attrs["env_args"])
            model = mc.simclip.load_model(xml)
            cache[key] = (model, states[:, 1:1 + model.nq], hz)
        model, qpos, hz = cache[key]
        with open(os.path.join(root, os.path.splitext(l["video"])[0] + ".json")) as fh:
            meta = json.load(fh)
        meta["bodies"] = mc.body_positions(model, qpos, hz, meta)
        o = P3.TEMPLATES[l["task"]](meta["facts"], meta)
        items = set()
        for cam, scene in mc.SCENE_TEXT.items():
            items |= set(C.scan_report(f"{scene} {o['action_text']}", o["claims"])["uncovered_items"])
        fields = {"id": l["id"], "video": l["video"], "source": l["source"], "task": l["task"],
                  "episode_key": l["episode_key"], "split": l["split"], "camera": l["camera"],
                  "evidence_type": "sim_state", "scene_text": l["scene_text"], "action_text": o["action_text"],
                  "claims": o["claims"], "prompt_made_by": "template:mimicgen_v3",
                  "template_id": f"mimicgen/{l['task']}", "template_variant": P3.variant_id(l["task"], o),
                  "variant_conditions": o["variant_conditions"], "unmeasured": sorted(items),
                  **{k: l[k] for k in KEEP}, "variant_key": o["variant_key"],
                  "template_expected": not o["notes"], "template_notes": o["notes"]}
        line, r = C.make_line(root, fields)
        extra = sorted(set(r["uncovered_items"]) - items)
        if extra:  # e.g. an unmeasured 'then' (order) found only with the clip's measured event times
            fields["unmeasured"] = sorted(items | set(extra))
            line, r = C.make_line(root, fields)
        if r["problems"] or r["conditions_ok"] is False:
            rejected.append({"id": l["id"], "problems": r["problems"], "conditions": r["conditions"],
                             "action_text": o["action_text"]})
            stats["rejected"] += 1
            continue
        out.append(line)
        stats["ok"] += 1
        stats["warning" if o["notes"] else "clean"] += 1
    variants = collections.Counter((l["template_variant"], l["camera"]) for l in out)
    print(dict(stats), "variants:", len({v for v, _ in variants}))
    if not a.dry_run:
        tmp = os.path.join(root, a.out + ".tmp")
        with open(tmp, "w") as fh:
            fh.write("".join(json.dumps(l) + "\n" for l in out))
        os.replace(tmp, os.path.join(root, a.out))
        with open(a.rejected, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rejected))
        print("wrote", os.path.join(root, a.out), len(out), "rejected ->", a.rejected)
    for r in rejected[:10]:
        print("REJECTED", r["id"], r["problems"][:2], r["action_text"][:120])


if __name__ == "__main__":
    main()
