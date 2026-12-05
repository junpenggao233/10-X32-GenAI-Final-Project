"""Collect everything the review page needs from the manifests, reviews and the export's check_report.json."""
import json, os, sys, collections
R = os.path.expanduser("~/sim_video/data/train_v1")
rep = json.load(open(sys.argv[1]))
out_path = sys.argv[2]
E = {e["id"]: e for e in rep["entries"]}
recs = {}
for f in ("reviews.jsonl", "reviews_libero.jsonl", "reviews_mimicgen.jsonl"):
    for n, raw in enumerate(open(f"{R}/{f}"), 1):
        if raw.strip():
            recs[f"{f}:{n}"] = json.loads(raw)
rstat = {r["where"]: r for r in rep["review_records"]}
lines = []
for mf in ("manifest_mimicgen.jsonl", "manifest_libero.jsonl", "manifest_aloha.jsonl"):
    for raw in open(f"{R}/{mf}"):
        lines.append(json.loads(raw))
def pen(l):
    """(depth mm of the deepest contact, class of the deepest pair > 3 mm, any gripper pair > 3 mm) or None (no state)."""
    f = l.get("facts")
    if not f:
        return None
    d = f.get("min_contact_dist_mm")
    depth = max(0.0, -d) if d is not None else 0.0
    grip, objs = set(f["gripper_bodies"]), f["objects"]
    def root_of(b):
        return next((o for o in objs if b == o or b.startswith(o.rsplit("_", 1)[0] + "_")), None)
    def kind(a, b):
        if any(o is not None and objs[o]["in_view_frac"] <= 0 for o in (root_of(a), root_of(b))):
            return "object never in view"
        if (a in grip) or (b in grip):
            return "gripper-object"
        if root_of(a) is not None and root_of(b) is not None:
            return "object-object"
        return "object-fixture"
    pens = f["penetrations"]
    if not pens:
        return depth, None, False
    p = max(pens, key=lambda p: -p[3])
    return depth, kind(p[1], p[2]), any((q[1] in grip) or (q[2] in grip) for q in pens)


variants = collections.OrderedDict()
pstats = collections.defaultdict(lambda: collections.Counter())
for l in lines:
    e = E[l["id"]]
    sel = e.get("selected_train", False)
    key = (l["source"], l["template_id"], l["template_variant"])
    v = variants.setdefault(key, {"clips": [], "n": 0, "n_pass": 0, "n_train_selected": 0, "n_test": 0,
                                  "status": collections.Counter(), "covered_by": collections.Counter()})
    v["n"] += 1
    v["status"][e["status"]] += 1
    v["n_pass"] += e["status"] == "pass"
    v["n_train_selected"] += sel
    v["n_test"] += (l["split"] == "test" and e["status"] == "pass")
    for w, verdict in e["covered_by"]:
        v["covered_by"][(w if recs[w]["scope"] == "template" else "clip review") + "|" + verdict] += 1
    v["clips"].append((l["id"], e["status"], sel))
    p = pen(l)
    for scope, ok in (("all", True), ("train_selected", sel)):
        if not ok:
            continue
        c = pstats[(l["source"], scope)]
        c["clips"] += 1
        if p is None:
            c["no_state"] += 1
            continue
        depth, k, anyg = p
        b = "lt3" if depth <= 3.0 else "3to5" if depth <= 5.0 else "5to10" if depth <= 10.0 else "gt10"
        c[b] += 1
        if k:
            c["deepest_" + k] += 1
            c["any_gripper_pair_gt3"] += anyg
        c["max_depth_x1000"] = max(c["max_depth_x1000"], int(round(depth * 1000)))
out_vars = []
for (src, tid, var), v in variants.items():
    trec = [(w, r) for w, r in recs.items() if r["scope"] == "template" and r["template_id"] == tid
            and r["template_variant"] == var]
    reviewed_ids = [i for _, r in trec for i in r["reviewed_clip_ids"]]
    byid = {i: (s, sel) for i, s, sel in v["clips"]}
    ex = next((i for i in reviewed_ids if byid.get(i, (None, False))[1]), None) or \
        next((i for i, s, sel in v["clips"] if sel), None) or \
        next((i for i, s, sel in v["clips"] if s == "pass"), None) or v["clips"][0][0]
    l = next(x for x in lines if x["id"] == ex)
    out_vars.append({
        "source": src, "template_id": tid, "template_variant": var, "n_clips": v["n"], "n_pass": v["n_pass"],
        "n_train_selected": v["n_train_selected"], "n_test": v["n_test"], "status": dict(v["status"]),
        "covered_by": dict(v["covered_by"]),
        "template_reviews": [{"where": w, "valid": rstat.get(w, {}).get("valid"), "why": rstat.get(w, {}).get("why"),
                              "covers": rstat.get(w, {}).get("covers"), "reviewer": r["reviewer"],
                              "verdict": r["verdict"], "date": r["date"], "n_reviewed": len(r["reviewed_clip_ids"]),
                              "camera_family": r["camera_family"], "note": r["note"]} for w, r in trec],
        "example": {"id": ex, "status": E[ex]["status"], "selected_train": E[ex].get("selected_train", False),
                    "reviewed_in_template_review": ex in reviewed_ids, "camera": l["camera"], "split": l["split"],
                    "task": l["task"], "evidence_type": l["evidence_type"],
                    "sheet": l["video"][:-4] + "_sheet.png", "prompt": l["prompt"], "claims": l["claims"],
                    "unmeasured": l["unmeasured"], "variant_conditions": l["variant_conditions"],
                    "covered_by": E[ex]["covered_by"], "template_notes": l.get("template_notes", [])}})
LBY = {l["id"]: l for l in lines}
task_rows = collections.OrderedDict()
eps_by_src = collections.defaultdict(set)
heldout = collections.defaultdict(list)
for l in lines:
    e = E[l["id"]]
    row = task_rows.setdefault((l["source"], l["task"]), {"source": l["source"], "task": l["task"], "train": 0,
                                                          "cams": collections.Counter(), "pool": 0})
    row["pool"] += 1
    if e.get("selected_train"):
        row["train"] += 1
        row["cams"][l["camera"]] += 1
        eps_by_src[l["source"]].add(l["episode_key"])
    elif l["split"] == "test":
        heldout["test"].append(l["id"])
    elif e["status"] == "fail":
        heldout["fail"].append((l["id"], e["problems"][0][:160] if e["problems"] else ""))
    elif e["status"] == "needs_review":
        heldout["needs_review"].append((l["id"], l["template_variant"]))
    else:
        heldout["pass_not_selected"].append((l["id"], l["source"], l["episode_key"]))
json.dump({"variants": out_vars,
           "task_rows": [dict(r, cams=dict(r["cams"])) for r in task_rows.values()],
           "train_episodes_by_source": {k: len(v) for k, v in eps_by_src.items()},
           "heldout": heldout,
           "penetration": {f"{s}|{scope}": dict(c) for (s, scope), c in sorted(pstats.items())},
           "summary": rep["summary"], "export": rep.get("export"), "allocation": rep.get("allocation"),
           "checker": rep["checker"], "checker_sha256": rep["checker_sha256"], "created_utc": rep["created_utc"],
           "review_records": rep["review_records"]},
          open(out_path, "w"), indent=1)
print(len(out_vars), "variants")
