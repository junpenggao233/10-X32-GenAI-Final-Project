"""Merge the worker part files into <root>/manifest_mimicgen.jsonl, re-running the CURRENT templates on every line
(no rendering: facts come from ID.json, body positions from the recorded states).

Lines already in the root manifest (the pilot) are kept and re-templated too. A visual_review is kept only if the
action text is unchanged. Each rebuilt line goes through simclip.manifest_line_v2 (raises on any failing claim).

Usage: python finalize.py [--root ~/sim_video/data/train_v1] [--parts_dir parts] [--dry_run]
"""
import argparse
import glob
import json
import os
import sys

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimicgen_clips as mc  # noqa: E402

simclip, prompts = mc.simclip, mc.mimicgen_prompts
EXTRA_KEYS = ("file", "demo", "hdf5", "episode_s", "window_rule")


def retemplate(root, line, cache):
    key = (line["hdf5"], line["demo"])
    if key not in cache:
        cache.clear()
        with h5py.File(os.path.join(mc.DATA, line["hdf5"]), "r") as f:
            xml = f["data"][line["demo"]].attrs["model_file"]
            states = f["data"][line["demo"]]["states"][:]
            hz = simclip.control_hz_from_env_args(f["data"].attrs["env_args"])
        model = simclip.load_model(xml)
        cache[key] = (model, states[:, 1:1 + model.nq], hz)
    model, qpos, hz = cache[key]
    with open(os.path.join(root, os.path.splitext(line["video"])[0] + ".json")) as fh:
        meta = json.load(fh)
    meta["bodies"] = mc.body_positions(model, qpos, hz, meta)
    action, claims, expected, notes = prompts.TEMPLATES[line["task"]](meta["facts"], meta)
    review = line.get("visual_review") if action == line["action_text"] else None
    new = simclip.manifest_line_v2(
        root, line["video"], line["source"], line["task"], line["episode_key"], line["split"], line["camera"],
        line["scene_text"], action, claims, prompt_made_by=f"template:{line['task']}_v2", visual_review=review,
        extra={**{k: line[k] for k in EXTRA_KEYS}, "template_expected": expected, "template_notes": notes})
    return new, action != line["action_text"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="~/sim_video/data/train_v1")
    p.add_argument("--parts_dir", default=os.path.join(mc.HERE, "parts"))
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    root = os.path.expanduser(a.root)
    target = os.path.join(root, "manifest_mimicgen.jsonl")
    lines = []
    for path in [target] + sorted(glob.glob(os.path.join(a.parts_dir, "manifest_part*.jsonl"))):
        if os.path.exists(path):
            with open(path) as fh:
                lines += [json.loads(l) for l in fh if l.strip()]
    seen, uniq = set(), []
    for l in lines:
        if l["id"] not in seen:
            seen.add(l["id"])
            uniq.append(l)
    uniq.sort(key=lambda l: (l["source"], l["task"], l["file"], int(l["demo"].split("_")[1]), l["camera"]))
    out, changed, failed, cache = [], 0, [], {}
    for l in uniq:
        try:
            new, ch = retemplate(root, l, cache)
        except Exception as e:  # noqa: BLE001
            failed.append((l["id"], f"{type(e).__name__}: {e}"[:300]))
            continue
        out.append(new)
        changed += ch
    print(f"lines {len(uniq)}, text changed {changed}, failed {len(failed)}")
    for i, e in failed:
        print("  FAILED", i, e)
    if not a.dry_run:
        tmp = target + ".tmp"
        with open(tmp, "w") as fh:
            fh.write("".join(json.dumps(l) + "\n" for l in out))
        os.replace(tmp, target)
        print("wrote", target, len(out))


if __name__ == "__main__":
    main()
