"""Split the simulations (episodes) of a dataset into train / val / test.

Each simulation (one episode_key) is rendered from one or more cameras. A val or test simulation keeps ONE
camera view in its split; its other views are DROPPED (removed from the manifests), so no view of a val/test
simulation is ever used for training.

With --reset_splits, every existing val/test line is first set back to "train" (so the new test and val sets
are exactly n_test and n_val clips). Without it, existing val/test lines are left as they are.

Which simulations can go to val/test (all four must hold):
  * every clip of the episode has split "train",
  * evidence_type == "sim_state" (a real simulation, not e.g. aloha_human),
  * at least one of its clips has status "pass" in the check report (the checker exports only passing clips),
  * none of its clips is listed in a review record (dropping a reviewed clip would invalidate the review).

Selection: n_test simulations first, then n_val from the rest. Per source, the count is proportional to the
number of eligible simulations (largest remainder). Inside a source, simulations are taken round-robin over its
tasks (task order and episode order shuffled with the seed), so many tasks are covered. The kept camera is the
passing camera used least so far in that split and source.

Outputs (in --out; the input files are not changed):
  <manifest basenames>      the manifests with the new split values and without the dropped views
  dropped_clips.txt         id and video of every dropped view
  split_assignment.json     inputs (sha256), settings, counts, and for every val/test episode: kept / dropped ids
  allocation_after_split.json   (with --allocation) train counts per source = min(requested, passing train clips
                            left after the split); the old counts may no longer be feasible

Example (on the machine that has the data):
  python make_split.py --root ~/sim_video/data/train_v1 \\
      --manifests manifest_mimicgen.jsonl manifest_libero.jsonl manifest_aloha.jsonl \\
      --reviews reviews.jsonl reviews_libero.jsonl reviews_mimicgen.jsonl \\
      --report check_report.json --allocation allocation_train_v1.json \\
      --reset_splits --n_test 50 --n_val 100 --seed 0 --out split_v1
Then copy the new manifests over the old ones (keep a backup) and run check_dataset.py with
--allocation split_v1/allocation_after_split.json.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def resolve(root, p):
    return p if os.path.isabs(p) else os.path.join(root, p)


def read_manifest(path):
    """Return the raw lines and the parsed entries (None for blank lines)."""
    raw, parsed = [], []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            raw.append(line)
            s = line.strip()
            if not s:
                parsed.append(None)
                continue
            try:
                d = json.loads(s)
            except json.JSONDecodeError as ex:
                sys.exit(f"{path}:{n}: invalid JSON ({ex})")
            for k in ("id", "episode_key", "split", "camera", "source", "task"):
                if not isinstance(d.get(k), str):
                    sys.exit(f"{path}:{n}: missing or non-string key {k!r}")
            parsed.append(d)
    return raw, parsed


def reviewed_ids(paths):
    ids = set()
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if isinstance(r.get("reviewed_clip_ids"), list):
                    ids.update(x for x in r["reviewed_clip_ids"] if isinstance(x, str))
                if isinstance(r.get("id"), str):
                    ids.add(r["id"])
    return ids


def non_passing_ids(report_path):
    """Ids whose status is not 'pass', from a full check_report.json ('entries') or its summary
    ('non_passing_entries')."""
    with open(report_path) as f:
        rep = json.load(f)
    if isinstance(rep.get("entries"), list) and rep["entries"]:
        return {e["id"] for e in rep["entries"] if e.get("status") != "pass" and isinstance(e.get("id"), str)}
    if isinstance(rep.get("non_passing_entries"), list):
        return {e["id"] for e in rep["non_passing_entries"] if isinstance(e.get("id"), str)}
    sys.exit(f"{report_path}: has neither 'entries' nor 'non_passing_entries'")


def largest_remainder(n, sizes):
    """Integer counts per key, proportional to sizes, summing to n."""
    total = sum(sizes.values())
    if n > total:
        sys.exit(f"asked for {n} simulations but only {total} are eligible")
    exact = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(x) for k, x in exact.items()}
    rest = sorted(sizes, key=lambda k: (-(exact[k] - out[k]), k))
    for k in rest[: n - sum(out.values())]:
        out[k] += 1
    return out


def pick(split, quota, pool, rng):
    """Round-robin over tasks inside each source. pool: source -> task -> [episode_key]. Removes the picks."""
    chosen = []
    for src in sorted(quota):
        tasks = sorted(pool[src])
        rng.shuffle(tasks)
        for t in tasks:
            rng.shuffle(pool[src][t])
        need = quota[src]
        while need > 0:
            progress = False
            for t in tasks:
                if need and pool[src][t]:
                    chosen.append((src, pool[src][t].pop()))
                    need -= 1
                    progress = True
            if not progress:
                sys.exit(f"{split}: source {src} ran out of eligible simulations")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="dataset folder; relative paths are read from here")
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--reviews", nargs="*", default=[])
    p.add_argument("--report", required=True, help="check_report.json of the current manifests")
    p.add_argument("--allocation", default=None, help="current train allocation json (optional)")
    p.add_argument("--n_test", type=int, default=50)
    p.add_argument("--n_val", type=int, default=100)
    p.add_argument("--reset_splits", action="store_true", help="first set every existing val/test line to train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="output folder (must not be --root)")
    a = p.parse_args()

    root = os.path.realpath(a.root)
    out = os.path.realpath(resolve(root, a.out))
    if out == root:
        sys.exit("--out must differ from --root, so the input manifests are never overwritten")
    manifests = [resolve(root, m) for m in a.manifests]
    reviews = [resolve(root, r) for r in a.reviews]
    report = resolve(root, a.report)
    if len({os.path.basename(m) for m in manifests}) != len(manifests):
        sys.exit("manifest basenames must be distinct (outputs keep the basenames)")

    data = {m: read_manifest(m) for m in manifests}
    entries = [d for m in manifests for d in data[m][1] if d is not None]
    reset = set()
    if a.reset_splits:
        for d in entries:
            if d["split"] != "train":
                reset.add(d["id"])
                d["split"] = "train"
    ids = [d["id"] for d in entries]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate clip ids across the manifests")
    by_ep = collections.defaultdict(list)
    for d in entries:
        by_ep[d["episode_key"]].append(d)
    conflicts = sorted(k for k, cl in by_ep.items() if len({c["split"] for c in cl}) > 1)
    if conflicts:
        sys.exit(f"input: {len(conflicts)} episodes already have clips in several splits (check_dataset fails "
                 f"them too), e.g. {conflicts[:5]}")
    bad = non_passing_ids(report)
    unknown = bad - set(ids)
    if unknown:
        print(f"warning: {len(unknown)} non-passing ids of the report are not in the manifests "
              f"(report from other manifests?)", file=sys.stderr)
    reviewed = reviewed_ids(reviews)

    # Eligible simulations, and why the others are not.
    why = collections.Counter()
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in sorted(by_ep):
        clips = by_ep[k]
        if any(c["split"] != "train" for c in clips):
            why["not all clips in train"] += 1
        elif any(c.get("evidence_type") != "sim_state" for c in clips):
            why["no simulator state"] += 1
        elif not any(c["id"] not in bad for c in clips):
            why["no passing clip"] += 1
        elif any(c["id"] in reviewed for c in clips):
            why["a clip is listed in a review"] += 1
        elif len({c["source"] for c in clips}) != 1 or len({c["task"] for c in clips}) != 1:
            why["clips disagree on source/task"] += 1
        else:
            pool[clips[0]["source"]][clips[0]["task"]].append(k)
    sizes = {s: sum(len(v) for v in pool[s].values()) for s in pool}

    assign, cam_count = {}, collections.Counter()
    quotas = {}
    for split, n in (("test", a.n_test), ("val", a.n_val)):
        sizes_now = {s: sum(len(v) for v in pool[s].values()) for s in pool}
        quotas[split] = largest_remainder(n, sizes_now)
        for src, k in pick(split, quotas[split], pool, random.Random(f"{a.seed}-{split}")):
            passing = sorted((c for c in by_ep[k] if c["id"] not in bad), key=lambda c: c["camera"])
            kept = min(passing, key=lambda c: (cam_count[(split, src, c["camera"])], c["camera"]))
            cam_count[(split, src, kept["camera"])] += 1
            assign[k] = {"split": split, "source": src, "task": kept["task"], "kept_id": kept["id"],
                         "kept_camera": kept["camera"],
                         "dropped_ids": sorted(c["id"] for c in by_ep[k] if c["id"] != kept["id"])}

    new_split = {v["kept_id"]: v["split"] for v in assign.values()}
    dropped = {i for v in assign.values() for i in v["dropped_ids"]}

    # Build the new manifests in memory.
    new_lines = {}
    for m in manifests:
        raw, parsed = data[m]
        lines = []
        for r, d in zip(raw, parsed):
            if d is None:
                lines.append(r)
            elif d["id"] in dropped:
                continue
            elif d["id"] in new_split or d["id"] in reset:
                d = dict(d, split=new_split.get(d["id"], "train"))
                lines.append(json.dumps(d, ensure_ascii=False) + "\n")
            else:
                lines.append(r if r.endswith("\n") else r + "\n")
        new_lines[m] = lines

    # Check them before anything is written.
    after = [json.loads(l) for m in manifests for l in new_lines[m] if l.strip()]
    splits_of = collections.defaultdict(set)
    for d in after:
        splits_of[d["episode_key"]].add(d["split"])
    assert all(len(s) == 1 for s in splits_of.values()), "an episode is in two splits"
    assert not dropped & {d["id"] for d in after}, "a dropped clip is still in a manifest"
    assert not dropped & reviewed, "a dropped clip is listed in a review"
    for split, n in (("test", a.n_test), ("val", a.n_val)):
        new = [d for d in after if d["id"] in new_split and d["split"] == split]
        assert len(new) == n and len({d["episode_key"] for d in new}) == n, f"{split}: wrong count"
        assert all(d["id"] not in bad for d in new), f"{split}: a kept clip does not pass"
        if a.reset_splits:
            assert sum(d["split"] == split for d in after) == n, f"{split}: old {split} lines remain"

    # Write the outputs.
    os.makedirs(out, exist_ok=True)
    for m in manifests:
        with open(os.path.join(out, os.path.basename(m)), "w") as f:
            f.writelines(new_lines[m])
    vid = {d["id"]: d.get("video") for d in entries}
    with open(os.path.join(out, "dropped_clips.txt"), "w") as f:
        for i in sorted(dropped):
            f.write(f"{i}\t{vid[i]}\n")

    # Counts.
    def count(split):
        c = collections.Counter()
        for d in after:
            if d["split"] == split and d["id"] not in bad:
                c[d["source"]] += 1
        return dict(sorted(c.items()))
    counts = {s: {"passing_clips_by_source": count(s),
                  "episodes": len({d["episode_key"] for d in after if d["split"] == s})}
              for s in ("train", "val", "test")}
    counts["new_by_split_source_camera"] = {f"{s}/{src}/{cam}": n for (s, src, cam), n in sorted(cam_count.items())}
    counts["new_by_split_source_task"] = dict(sorted(collections.Counter(
        f"{v['split']}/{v['source']}/{v['task']}" for v in assign.values()).items()))

    alloc_out = None
    if a.allocation:
        with open(resolve(root, a.allocation)) as f:
            alloc = json.load(f)
        avail = counts["train"]["passing_clips_by_source"]
        srcs = {s: min(n, avail.get(s, 0)) for s, n in alloc["sources"].items()}
        alloc_out = dict(alloc, sources=srcs, total=sum(srcs.values()),
                         note=f"After make_split.py (seed {a.seed}, test {a.n_test}, val {a.n_val}): each source = "
                              f"min(previous request, passing train clips left). Previous: {alloc['sources']}.")
        with open(os.path.join(out, "allocation_after_split.json"), "w") as f:
            json.dump(alloc_out, f, indent=1)

    info = {"inputs": {"manifests": {m: sha256(m) for m in manifests},
                       "reviews": {r: sha256(r) for r in reviews}, "report": {report: sha256(report)},
                       "allocation": a.allocation},
            "settings": {"n_test": a.n_test, "n_val": a.n_val, "seed": a.seed, "reset_splits": a.reset_splits},
            "reset_to_train": sorted(reset),
            "eligible_by_source": dict(sorted(sizes.items())), "not_eligible": dict(why),
            "quota_by_split_source": quotas, "counts": counts, "dropped_clips": len(dropped),
            "episodes": dict(sorted(assign.items()))}
    with open(os.path.join(out, "split_assignment.json"), "w") as f:
        json.dump(info, f, indent=1)

    if reset:
        print(f"reset to train: {len(reset)} clips that were in val/test")
    print(f"simulations: {len(by_ep)}, eligible for val/test: {sum(sizes.values())} {dict(sorted(sizes.items()))}")
    print(f"not eligible: {dict(why)}")
    for s in ("test", "val"):
        print(f"{s}: {sum(quotas[s].values())} simulations, one view each: {quotas[s]}")
    print(f"dropped views: {len(dropped)}")
    for s in ("train", "val", "test"):
        print(f"{s} after split: passing clips {counts[s]['passing_clips_by_source']}, episodes {counts[s]['episodes']}")
    if alloc_out:
        print(f"allocation_after_split.json: {alloc_out['sources']} total {alloc_out['total']}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
