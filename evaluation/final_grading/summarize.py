"""Table rows of graded video sets: pass rate per check, videos that pass all five checks, mean e_flow.

Each --row KEY NAME GRADING FLOW adds one row, in the order given:
  KEY      short name; per_video.csv has the columns KEY_count, ..., KEY_task, KEY_e_flow
  NAME     row name in the table
  GRADING  a grading folder of grade_videos.py (consensus.csv, grades_sol.csv, grades_claude.csv,
           disagreements.csv, round2_sol.csv, round2_claude.csv), or a consensus.csv file alone (for example
           ../grading/consensus.csv of the midway grading; such a row has no grader statistics)
  FLOW     metrics.csv of ../flow/flow_metrics.py (column e_flow per id), or - for no e_flow
A row whose grading folder holds human_review.csv gets ", with a human reviewer's decisions" after its name.
Reference row (--reference KEY; default: the first row given as a grading folder): when a later row has a
subset of its videos, the reference row is repeated on that subset just before it ("<name>, the same N videos").

Outputs in --out: table.csv, table.md (with the grader statistics), per_video.csv (one row per test video).
"""
import argparse, csv, os
import numpy as np

CHECKS = ["count", "force", "shape", "contact", "task"]
REVIEW_NOTE = ", with a human reviewer's decisions"
rd = lambda p: list(csv.DictReader(open(p)))


def load(grading, flow_path):
    """Consensus grades {id: row}, e_flow {id: value}, grader statistics (None for a consensus file alone), and
    whether a human_review.csv was applied."""
    flow = {} if flow_path == "-" else {r["id"]: float(r["e_flow"]) for r in rd(flow_path)}
    if not os.path.isdir(grading):
        return {r["id"]: r for r in rd(grading)}, flow, None, False
    G = grading
    cons = {r["id"]: r for r in rd(os.path.join(G, "consensus.csv"))}
    s = {r["id"]: r for r in rd(os.path.join(G, "grades_sol.csv"))}
    c = {r["id"]: r for r in rd(os.path.join(G, "grades_claude.csv"))}
    dis = rd(os.path.join(G, "disagreements.csv"))
    r2s, r2c = rd(os.path.join(G, "round2_sol.csv")), rd(os.path.join(G, "round2_claude.csv"))
    n_r2 = sum(a["decision"] == b["decision"] for a, b in zip(r2s, r2c))
    agree = {k: np.mean([s[i][k] == c[i][k] for i in cons]) for k in CHECKS}
    stats = {"decisions": 5 * len(cons), "round1_agree": 5 * len(cons) - len(dis), "round2_agree": n_r2,
             "adjudicated": len(dis) - n_r2, "videos_with_disagreement": len({x["id"] for x in dis}),
             "agree_by_check": agree,
             "sol_pass": {k: np.mean([s[i][k] == "1" for i in cons]) for k in CHECKS},
             "claude_pass": {k: np.mean([c[i][k] == "1" for i in cons]) for k in CHECKS}}
    return cons, flow, stats, os.path.exists(os.path.join(G, "human_review.csv"))


def row(name, cons, flow, ids):
    r = {"method": name, "videos": len(ids)}
    for k in CHECKS:
        r[k] = round(100 * np.mean([cons[i][k] == "1" for i in ids]))
    r["all_five"] = sum(all(cons[i][k] == "1" for k in CHECKS) for i in ids)
    r["e_flow"] = f"{np.mean([flow[i] for i in ids]):.3f}" if flow and all(i in flow for i in ids) else ""
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--row", nargs=4, action="append", required=True, metavar=("KEY", "NAME", "GRADING", "FLOW"))
    p.add_argument("--reference", default="", help="KEY of the reference row")
    p.add_argument("--out", required=True, help="output folder")
    a = p.parse_args()
    data = {}
    for key, name, grading, flow_path in a.row:
        cons, flow, st, reviewed = load(grading, flow_path)
        data[key] = {"name": name, "cons": cons, "flow": flow, "stats": st, "note": REVIEW_NOTE if reviewed else ""}
    ref = a.reference or next(k for k in data if data[k]["stats"] is not None)
    R = data[ref]
    rows, stats, after_ref = [], {}, False
    for key, d in data.items():
        ids = list(d["cons"])
        if after_ref and set(ids) < set(R["cons"]):
            rows.append(row(f"{R['name']}, the same {len(ids)} videos" + R["note"], R["cons"], R["flow"], ids))
        rows.append(row(d["name"] + d["note"], d["cons"], d["flow"], ids))
        if d["stats"] is not None:
            stats[d["name"]] = d["stats"]
        after_ref = after_ref or key == ref
    os.makedirs(a.out, exist_ok=True)
    keys = ["method", "videos"] + CHECKS + ["all_five", "e_flow"]
    with open(os.path.join(a.out, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    md = ["| Method | Videos | Count | Force | Shape | Contact | Task | All five pass | e_flow (mean) |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['method']} | {r['videos']} | " + " | ".join(f"{r[k]}%" for k in CHECKS)
           + f" | {r['all_five']} | {r['e_flow']} |" for r in rows]
    md += ["", "Pass rate = percentage of videos that pass the check (higher is better); e_flow: lower is better.", "",
           "| Condition | Decisions | Same in round 1 | Same in round 2 | Decided after looking at the frames "
           "| Videos with a disagreement |", "|---|---|---|---|---|---|"]
    md += [f"| {n} | {s['decisions']} | {s['round1_agree']} | {s['round2_agree']} | {s['adjudicated']} "
           f"| {s['videos_with_disagreement']} |" for n, s in stats.items()]
    md += ["", "Round-1 pass rate of each grader (Sol 6.2 / Claude Opus 5.5), in %:", "",
           "| Condition | " + " | ".join(k.capitalize() for k in CHECKS) + " |", "|---|" + "---|" * 5]
    md += [f"| {n} | " + " | ".join(f"{100*s['sol_pass'][k]:.0f} / {100*s['claude_pass'][k]:.0f}" for k in CHECKS)
           + " |" for n, s in stats.items()]
    open(os.path.join(a.out, "table.md"), "w").write("\n".join(md) + "\n")
    # one row per test video: the reference row's videos first, then any others; every row KEY gives six columns
    ids = list(R["cons"]) + [i for d in data.values() for i in d["cons"] if i not in R["cons"]]
    ids = list(dict.fromkeys(ids))
    with open(os.path.join(a.out, "per_video.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"] + [f"{key}_{k}" for key in data for k in CHECKS + ["e_flow"]])
        for i in ids:
            out = [i]
            for d in data.values():
                cons, flow = d["cons"], d["flow"]
                out += [cons[i][k] if i in cons else "" for k in CHECKS]
                out += [f"{flow[i]:.3f}" if i in flow else ""]
            w.writerow(out)
    print("\n".join(md))


if __name__ == "__main__":
    main()
