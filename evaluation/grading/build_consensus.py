"""Consensus grades from two graders.

Rule: round-1 agreement -> that grade; else round-2 agreement -> that decision; else the decision in
adjudication.csv (id,check,decision,reason), written after looking at the frames. Decisions in human_review.csv
(same columns; written by a human reviewer after watching the videos) replace any of the above.
Writes consensus.csv (id,count,force,shape,contact,task,source) and prints pass rates per check.
"""
import csv, os, sys

G = os.path.dirname(os.path.abspath(__file__))
CHECKS = ["count", "force", "shape", "contact", "task"]
rd = lambda f: list(csv.DictReader(open(os.path.join(G, f))))
order = [r["id"] for r in rd("videos.csv")]
a = {r["id"]: r for r in rd("grades_gpt.csv")}
b = {r["id"]: r for r in rd("grades_claude.csv")}
dis = rd("disagreements.csv")
r2a, r2b = rd("round2_gpt.csv"), rd("round2_claude.csv")
for r2 in (r2a, r2b):
    assert [(x["id"], x["check"]) for x in r2] == [(x["id"], x["check"]) for x in dis], "round-2 rows differ"
adj = {(x["id"], x["check"]): x for x in rd("adjudication.csv")} if os.path.exists(os.path.join(G, "adjudication.csv")) else {}

human = {(x["id"], x["check"]): x for x in rd("human_review.csv")} if os.path.exists(os.path.join(G, "human_review.csv")) else {}
out, open_items, src_count = {i: {"id": i} for i in order}, [], {"round 1": 0, "round 2": 0, "adjudicated": 0}
for i in order:
    for c in CHECKS:
        if a[i][c].strip() == b[i][c].strip():
            out[i][c] = a[i][c].strip(); src_count["round 1"] += 1
for x, ya, yb in zip(dis, r2a, r2b):
    k = (x["id"], x["check"])
    if ya["decision"].strip() == yb["decision"].strip():
        out[x["id"]][x["check"]] = ya["decision"].strip(); src_count["round 2"] += 1
    elif k in adj:
        out[x["id"]][x["check"]] = adj[k]["decision"].strip(); src_count["adjudicated"] += 1
    else:
        open_items.append((x["id"], x["check"], ya["decision"], ya["reason"], yb["decision"], yb["reason"]))
if open_items:
    print(f"{len(open_items)} decisions still open (need adjudication.csv):")
    for it in open_items:
        print(" ", it[0], it[1], "| gpt", it[2], it[3], "| claude", it[4], it[5])
    sys.exit(1)
changed = []
for (i, c), x in human.items():
    assert i in out and c in CHECKS, (i, c)
    if out[i][c] != x["decision"].strip():
        changed.append((i, c, out[i][c], x["decision"].strip()))
    out[i][c] = x["decision"].strip()
src_count["human"] = len(human)
for i, c, old, new in changed:
    print(f"human review: {i} {c}: {old} -> {new}")
with open(os.path.join(G, "consensus.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id"] + CHECKS)
    w.writeheader(); w.writerows(out[i] for i in order)
n = len(order)
print("decided by:", src_count)
print("consensus pass %:", {c: round(100 * sum(out[i][c] == "1" for i in order) / n) for c in CHECKS},
      "| all five:", sum(all(out[i][c] == "1" for c in CHECKS) for i in order), "of", n)
