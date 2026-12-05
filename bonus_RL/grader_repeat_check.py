"""How repeatable are the rewards? Grades the cached frame sheets of finished groups a second time and compares the
two gradings with the spread of the rewards inside each group.
  python3 grader_repeat_check.py <reward_cache folder> [more folders] --out repeat_check.jsonl [--max_groups N]
noise  = std(reward of grading 1 - reward of grading 2) / sqrt(2)   (std of one grading around the video's mean)
spread = std of the rewards inside a group (what the advantages are computed from)
"""
import argparse, glob, json, math, os, statistics as st
import vlm_reward as V

ap = argparse.ArgumentParser()
ap.add_argument("caches", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--max_groups", type=int, default=0); ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()
groups = [d for c in a.caches for d in sorted(glob.glob(os.path.join(c, "it*")))
          if os.path.exists(os.path.join(d, "rewards.json"))]
groups = groups[:a.max_groups] if a.max_groups else groups
done = {json.loads(l)["group"] for l in open(a.out)} if os.path.exists(a.out) else set()
for d in groups:
    if d in done:
        continue
    req, first = json.load(open(os.path.join(d, "request.json"))), json.load(open(os.path.join(d, "rewards.json")))
    res = V.grade_many([(i, os.path.join(d, s), req["prompt"]) for i, s in enumerate(req["sheets"])],
                       workers=a.workers, layout=req.get("layout", "pairs"))
    with open(a.out, "a") as f:
        f.write(json.dumps({"group": d, "id": req["id"], "first": [x["reward"] for x in first["results"]],
                            "second": [res[i]["reward"] for i in range(len(req["sheets"]))],
                            "second_details": [res[i] for i in range(len(req["sheets"]))]}) + "\n")
rows = [json.loads(l) for l in open(a.out)]
diffs, spreads = [], []
for r in rows:
    pairs = [(x, y) for x, y in zip(r["first"], r["second"]) if x is not None and y is not None]
    d = [x - y for x, y in pairs]
    diffs += d
    spread = st.pstdev([x for x, _ in pairs])
    spreads.append(spread)
    rank = V.spearman([x for x, _ in pairs], [y for _, y in pairs])
    print(f"{os.path.basename(r['group'])} {r['id'][:38]:38s} spread {spread:.2f} | mean abs change between gradings "
          f"{st.mean(abs(x) for x in d):.2f} | rank correlation of the two gradings {rank:.2f}")
noise = st.pstdev(diffs) / math.sqrt(2)
print(f"videos {len(diffs)} | noise of one grading {noise:.2f} | mean spread inside a group {st.mean(spreads):.2f} | "
      f"share of the spread's variance that is noise: {min(1.0, noise**2 / st.mean(s*s for s in spreads)):.0%}")
