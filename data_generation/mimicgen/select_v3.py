"""Choose the clips to view for the v3 review records.

Template reviews: every variant with >= 5 clips and no template warnings gets 6 viewed clips (3 per camera when
possible, spread over the demos; at least 5 in total and every camera of the variant). Clip reviews: every clip of a
variant with < 5 clips and every clip with a template warning.

Writes OUT/plan.json {"template": {variant: [ids]}, "clip": [ids]} and OUT/ids_all.txt (board order).
Usage: python select_v3.py --manifest M.jsonl --out DIR
"""
import argparse
import collections
import json
import os


def spread(ls, n):
    ls = sorted(ls, key=lambda l: int(l["demo"].split("_")[1]))
    if len(ls) <= n:
        return ls
    step = len(ls) / n
    return [ls[int(k * step)] for k in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    lines = [json.loads(l) for l in open(os.path.expanduser(a.manifest)) if l.strip()]
    by = collections.defaultdict(list)
    for l in lines:
        by[l["template_variant"]].append(l)
    plan = {"template": {}, "clip": []}
    for v, ls in sorted(by.items()):
        warned = [l for l in ls if l["template_notes"]]
        clean = [l for l in ls if not l["template_notes"]]
        plan["clip"] += [l["id"] for l in warned]
        if len(clean) >= 5:
            cams = collections.defaultdict(list)
            for l in clean:
                cams[l["camera"]].append(l)
            pick = []
            for cam, cl in sorted(cams.items()):
                pick += spread(cl, 3)
            if len(pick) < 5:  # one camera has < 3 clips: fill from the other
                rest = [l for l in clean if l not in pick]
                pick += spread(rest, 5 - len(pick))
            plan["template"][v] = [l["id"] for l in pick]
        else:
            plan["clip"] += [l["id"] for l in clean]
    os.makedirs(a.out, exist_ok=True)
    json.dump(plan, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    order = [i for ids in plan["template"].values() for i in ids] + plan["clip"]
    open(os.path.join(a.out, "ids_all.txt"), "w").write("\n".join(order) + "\n")
    print(f"template reviews: {len(plan['template'])} variants, {sum(map(len, plan['template'].values()))} clips; "
          f"clip reviews: {len(plan['clip'])} clips; total to view {len(order)}")


if __name__ == "__main__":
    main()
