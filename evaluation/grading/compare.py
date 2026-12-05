"""Compare two graders (grades_gpt.csv, grades_claude.csv), and, if consensus.csv exists, report its pass rates.

Prints per-check pass rates of each grader, the agreement rate, and every disagreement (with both notes).
Writes disagreements.csv (id, check, gpt, claude, gpt_notes, claude_notes) for the second round.
"""
import csv, os

G = os.path.dirname(os.path.abspath(__file__))
CHECKS = ["count", "force", "shape", "contact", "task"]


def load(name):
    rows = list(csv.DictReader(open(os.path.join(G, name))))
    order = [r["id"] for r in csv.DictReader(open(os.path.join(G, "videos.csv")))]
    assert [r["id"] for r in rows] == order, f"{name}: ids or order differ from videos.csv"
    for r in rows:
        for c in CHECKS:
            assert r[c].strip() in ("0", "1"), f"{name} {r['id']} {c} = {r[c]!r}"
    return {r["id"]: r for r in rows}, order


a, order = load("grades_gpt.csv")
b, _ = load("grades_claude.csv")
n = len(order)
print(f"{'check':8s} {'GPT pass %':>10s} {'Claude pass %':>14s} {'agree %':>8s}")
dis = []
for c in CHECKS:
    pa = sum(a[i][c].strip() == "1" for i in order)
    pb = sum(b[i][c].strip() == "1" for i in order)
    ag = sum(a[i][c].strip() == b[i][c].strip() for i in order)
    print(f"{c:8s} {100*pa/n:10.0f} {100*pb/n:14.0f} {100*ag/n:8.0f}")
    dis += [{"id": i, "check": c, "gpt": a[i][c].strip(), "claude": b[i][c].strip(),
             "gpt_notes": a[i]["notes"], "claude_notes": b[i]["notes"]}
            for i in order if a[i][c].strip() != b[i][c].strip()]
tot = n * len(CHECKS)
print(f"overall agreement: {100*(tot-len(dis))/tot:.1f}% ({tot-len(dis)}/{tot} decisions); disagreements: {len(dis)}")
with open(os.path.join(G, "disagreements.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "check", "gpt", "claude", "gpt_notes", "claude_notes"])
    w.writeheader(); w.writerows(dis)

if os.path.exists(os.path.join(G, "consensus.csv")):
    cons, _ = load("consensus.csv")
    print("consensus pass %:", {c: round(100 * sum(cons[i][c].strip() == "1" for i in order) / n) for c in CHECKS})
