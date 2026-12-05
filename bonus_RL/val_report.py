"""Table of the validation check from the graders' local cache.

  python3 val_report.py <reward_cache folder> [--json out.json]
Every request folder holds request.json (number "it" = 100 * model + condition index, condition id) and, when it was
graded, rewards.json. Prints per model the mean reward, the paired difference to the frozen model (model 0) over the
conditions that have both rewards, and per grader the mean reward.
"""
import argparse, glob, json, math, os
from reward import reward_from_grades

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cache")
ap.add_argument("--json", default=None)
a = ap.parse_args()
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131]
table = {}                                   # {model: {condition id: result of the newest answered request}}
for d in sorted(glob.glob(os.path.join(a.cache, "it*_*")), key=os.path.getmtime):
    rq, rw = os.path.join(d, "request.json"), os.path.join(d, "rewards.json")
    if os.path.exists(rq) and os.path.exists(rw):
        q, r = json.load(open(rq)), json.load(open(rw))
        if r.get("nonce") == q.get("nonce") and len(r["results"]) == 1 and r["results"][0].get("reward") is not None:
            table.setdefault(q["it"] // 100, {})[q["id"]] = r["results"][0]
mean = lambda v: sum(v) / len(v)
models = sorted(table)
print("model = number of trained groups (0 = frozen model); reward r in [-5, 1]")
print("model  videos  mean reward   difference to model 0 (same conditions): mean +- standard error, 95 % interval, conditions higher")
out = {}
for k in models:
    ids = sorted(set(table[k]) & set(table.get(0, {})))
    d = [table[k][i]["reward"] - table[0][i]["reward"] for i in ids]
    line = f"{k:5d}  {len(table[k]):6d}  {mean([v['reward'] for v in table[k].values()]):+.2f}"
    if len(d) > 1:
        sd = math.sqrt(sum((x - mean(d)) ** 2 for x in d) / (len(d) - 1)); se = sd / math.sqrt(len(d))
        half = T95[len(d) - 2] * se if len(d) - 2 < len(T95) else 1.96 * se
        line += f"         {mean(d):+.2f} +- {se:.2f}, [{mean(d) - half:+.2f}, {mean(d) + half:+.2f}], {sum(x > 0 for x in d)} of {len(d)}"
    per = {}
    for v in table[k].values():
        for g in v.get("graders") or []:
            if g.get("grades") is not None:
                per.setdefault(g.get("grader", "?"), []).append(reward_from_grades(g["grades"]))
    line += "   per grader: " + ", ".join(f"{n} {mean(v):+.2f}" for n, v in sorted(per.items()))
    print(line)
    out[k] = {i: table[k][i]["reward"] for i in sorted(table[k])}
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
