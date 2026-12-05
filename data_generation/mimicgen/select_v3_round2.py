"""Plan the next review round: reuse every earlier viewing whose clip prompt is unchanged, and list the clips that
still have to be viewed.

Earlier results: DIR/reviews_*.json (round 1) and DIR/round2/reviews_*.json, with the prompts shown in DIR/texts.json
and DIR/round2/texts.json. A result counts only if the clip's current prompt equals the prompt shown.
Template variants (>= 5 clean clips): 6 picks (3 per camera when possible), earlier passes first. Others: every clip
(clip reviews). Writes DIR/round2/plan.json, DIR/round2/ids_new.txt, DIR/round2/texts.json (prompts of the new ids).

Usage: python select_v3_round2.py --manifest M.jsonl --dir review_v3
"""
import argparse
import collections
import glob
import json
import os


def load_results(d):
    res = {}
    for sub in ("", "round2", "round3", "round4"):
        texts_path = os.path.join(d, sub, "texts.json")
        if not os.path.exists(texts_path):
            continue
        shown = json.load(open(texts_path))
        for path in sorted(glob.glob(os.path.join(d, sub, "reviews_*.json"))):
            for r in json.load(open(path)):
                if r["id"] in shown and r["result"] != "uncertain":  # uncertain: view again (other frames)
                    res[(r["id"], shown[r["id"]]["prompt"])] = r
    return res


def spread(ls, n):
    ls = sorted(ls, key=lambda l: int(l["demo"].split("_")[1]))
    if len(ls) <= n:
        return ls
    step = len(ls) / n
    return [ls[int(k * step)] for k in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--round", default="round2")
    a = p.parse_args()
    lines = [json.loads(l) for l in open(os.path.expanduser(a.manifest)) if l.strip()]
    res = load_results(a.dir)
    known = lambda l: res.get((l["id"], l["prompt"]))  # noqa: E731
    by = collections.defaultdict(list)
    for l in lines:
        by[l["template_variant"]].append(l)
    plan, new = {"template": {}, "clip": []}, []
    for v, ls in sorted(by.items()):
        warned = [l for l in ls if l["template_notes"]]
        clean = [l for l in ls if not l["template_notes"]]
        cands = warned if len(clean) >= 5 else ls
        plan["clip"] += [l["id"] for l in cands]
        new += [l for l in cands if known(l) is None]
        if len(clean) < 5:
            continue
        pick = []
        for cam in sorted({l["camera"] for l in clean}):
            cl = [l for l in clean if l["camera"] == cam]
            passed = [l for l in cl if (known(l) or {}).get("result") == "pass"]
            fresh = [l for l in cl if known(l) is None]
            take = spread(passed, 3)
            take += spread(fresh, 3 - len(take)) if len(take) < 3 else []
            pick += take
        if len(pick) < 5:
            rest = [l for l in clean if l not in pick and (known(l) is None or known(l)["result"] == "pass")]
            pick += spread(rest, 5 - len(pick))
        plan["template"][v] = [l["id"] for l in pick]
        new += [l for l in pick if known(l) is None]
    out = os.path.join(a.dir, a.round)
    os.makedirs(out, exist_ok=True)
    json.dump(plan, open(os.path.join(out, "plan.json"), "w"), indent=1)
    seen, order = set(), []
    for l in sorted(new, key=lambda l: (l["task"], l["template_variant"], int(l["demo"].split("_")[1]), l["camera"])):
        if l["id"] not in seen:
            seen.add(l["id"])
            order.append(l)
    open(os.path.join(out, "ids_new.txt"), "w").write("".join(l["id"] + "\n" for l in order))
    json.dump({l["id"]: {"action_text": l["action_text"], "variant": l["template_variant"], "prompt": l["prompt"]}
               for l in order}, open(os.path.join(out, "texts.json"), "w"))
    print(f"template variants {len(plan['template'])}, clip-review clips {len(plan['clip'])}, to view now "
          f"{len(order)}:", dict(collections.Counter(l["task"] for l in order)))


if __name__ == "__main__":
    main()
