"""Result of the test-set step. The LoRA's videos (graded through val_eval.py, one request per video) are
compared, per test condition, with the frozen model's videos that were graded earlier by the same graders with the
same sheet layout (--baseline: the result file of `vlm_reward.py check --kind gen` on the baseline videos).

  python3 test_report.py <reward_cache folder> --baseline <gen.jsonl> [--json out.json]
Prints: mean reward of both models, the paired difference (LoRA minus frozen) with its standard error and 95 %
interval (t distribution), the same per grader, and per check the percentage of videos without a violation
(grade 0) and without a severe violation (grade 0 or 1); task: percentage with the task completed.
"""
import argparse, glob, json, math, os
from reward import reward_from_grades

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cache")
ap.add_argument("--baseline", required=True)
ap.add_argument("--json", default=None)
a = ap.parse_args()
CHECKS = ["count", "force", "shape", "contact"]
mean = lambda v: sum(v) / len(v)


def t95(df):
    """Two-sided 95 % quantile of the t distribution (table, then the normal value with the usual correction)."""
    T = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
    return T[df - 1] if df <= 30 else 1.960 + 2.372 / df + 2.82 / df ** 2      # df = 49 gives 2.010


def paired(d):
    m = mean(d); sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)); se = sd / math.sqrt(len(d))
    h = t95(len(d) - 1) * se
    return {"n": len(d), "mean": m, "sd": sd, "se": se, "low": m - h, "high": m + h,
            "higher": sum(x > 0 for x in d), "equal": sum(x == 0 for x in d), "lower": sum(x < 0 for x in d)}


base = {}
for line in open(a.baseline):
    r = json.loads(line)
    if r.get("reward") is not None and r.get("parsed") == 2:
        base[r["id"]] = r
lora = {}                                    # {condition id: result of the newest answered request}
for d in sorted(glob.glob(os.path.join(a.cache, "it*_*")), key=os.path.getmtime):
    rq, rw = os.path.join(d, "request.json"), os.path.join(d, "rewards.json")
    if os.path.exists(rq) and os.path.exists(rw):
        q, r = json.load(open(rq)), json.load(open(rw))
        if r.get("nonce") == q.get("nonce") and len(r["results"]) == 1 and r["results"][0].get("reward") is not None \
                and r["results"][0].get("parsed") == 2:
            lora[q["id"]] = {**r["results"][0], "layout": q.get("layout")}
ids = sorted(set(lora) & set(base))
print(f"videos with a reward: LoRA {len(lora)}, frozen model (earlier grading) {len(base)}, both {len(ids)}")
assert len(ids) > 1, "fewer than two conditions have both rewards"
layouts = {lora[i]["layout"] for i in ids} | {base[i].get("layout") for i in ids}
print("sheet layouts:", layouts)
per = lambda rec, name: next((reward_from_grades(g["grades"]) for g in rec["graders"] if g["grader"] == name and g["grades"] is not None), None)
out = {"n": len(ids), "ids": ids}
print("reward r in [-5, 1]; difference = LoRA minus frozen model, same condition")
for label, f in [("both graders", lambda rec: rec["reward"]), ("sol", lambda rec: per(rec, "sol")), ("claude", lambda rec: per(rec, "claude"))]:
    use = [i for i in ids if f(lora[i]) is not None and f(base[i]) is not None]
    p = paired([f(lora[i]) - f(base[i]) for i in use])
    out[label] = {"frozen_mean": mean([f(base[i]) for i in use]), "lora_mean": mean([f(lora[i]) for i in use]), **p}
    print(f"  {label:12s} frozen {out[label]['frozen_mean']:+.2f}   LoRA {out[label]['lora_mean']:+.2f}   difference {p['mean']:+.2f} +- {p['se']:.2f} "
          f"(standard error), 95 % interval [{p['low']:+.2f}, {p['high']:+.2f}], standard deviation {p['sd']:.2f}, n = {p['n']}; "
          f"conditions higher / equal / lower: {p['higher']} / {p['equal']} / {p['lower']}")
print("percentage of videos, mean over the two graders (frozen -> LoRA):")
out["checks"] = {}
for c in CHECKS + ["task"]:
    row = {}
    for name, recs in (("frozen", base), ("lora", lora)):
        g = [x["grades"][c] for i in ids for x in recs[i]["graders"] if x["grades"] is not None]
        # task: grade 1 = completed; the other checks: grade 0 = no violation, 1 = minor, 2 = severe
        row[name] = {"task_done": 100 * mean([v == 1 for v in g])} if c == "task" else \
                    {"no_violation": 100 * mean([v == 0 for v in g]), "not_severe": 100 * mean([v <= 1 for v in g])}
    out["checks"][c] = row
    if c == "task":
        print(f"  task completed:            {row['frozen']['task_done']:5.1f} -> {row['lora']['task_done']:5.1f}")
    else:
        print(f"  {c:8s} no violation: {row['frozen']['no_violation']:5.1f} -> {row['lora']['no_violation']:5.1f}    "
              f"no severe violation: {row['frozen']['not_severe']:5.1f} -> {row['lora']['not_severe']:5.1f}")
out["per_condition"] = {i: {"frozen": base[i]["reward"], "lora": lora[i]["reward"]} for i in ids}
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
