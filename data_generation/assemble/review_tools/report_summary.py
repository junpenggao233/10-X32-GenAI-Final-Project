"""check_report_summary.json: the parts of the export's check_report.json a reader needs (no per-entry evidence)."""
import json, sys, collections
r = json.load(open(sys.argv[1]))
non_pass = [{"id": e["id"], "source": e["source"], "task": e["task"], "status": e["status"],
             "first_problem": (e["problems"][0] if e["problems"] else None),
             "review_needs": e["review_needs"][:3], "review_notes": e["review_notes"][:2]}
            for e in r["entries"] if e["status"] != "pass"]
sel = collections.Counter((e["source"], e["status"], e["split"], bool(e.get("selected_train"))) for e in r["entries"])
out = {k: r[k] for k in ("checker", "checker_sha256", "created_utc", "root", "out", "manifests", "reviews", "settings",
                         "summary", "review_file_problems", "split_conflicts", "allocation", "export")}
out["review_records_invalid"] = [x for x in r["review_records"] if not x["valid"]]
out["review_records_valid"] = len([x for x in r["review_records"] if x["valid"]])
out["entries_by_source_status_split_selected"] = [list(k) + [v] for k, v in sorted(sel.items())]
out["non_passing_entries"] = non_pass
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(len(non_pass), out["summary"])
