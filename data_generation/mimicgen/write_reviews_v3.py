"""Write the v3 review records of the MimicGen clips that were viewed to <root>/reviews_mimicgen.jsonl.

Viewing results: review_v3/reviews_*.json (round 1, prompts shown in review_v3/texts.json) and
review_v3/round2/reviews_*.json (round 2, prompts in review_v3/round2/texts.json). A result is used only if the
clip's current prompt equals the prompt that was shown; a later round overrides an earlier one.
Plan: review_v3/round2/plan.json.
Template review (variant in plan["template"]): verdict "pass" only if every listed clip has a "pass" result for its
current prompt; otherwise no template review. Clip review (plan["clip"]): "pass" -> verdict pass, "fail" -> verdict
fail (the clip then fails), "uncertain" or not viewed -> no record. Clip records are bound to the current prompt and
video sha1 (check_dataset.clip_review).

Usage: python write_reviews_v3.py [--root ~/sim_video/data/train_v1] [--dir review_v3]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimicgen_prompts_v3 as P3  # noqa: E402

C = P3.C
REVIEWER = "mimicgen-agent"
DATE = "2026-11-19"
HOW = ("viewed on a 5-frame board (frames decoded from the MP4, cropped around the objects; endpoint frames zoomed in "
       "round 2) by a review subagent of the mimicgen agent; scene text checked on full first frames")


def results(d):
    res = {}
    for sub in ("", "round2", "round3", "round4"):
        tp = os.path.join(d, sub, "texts.json")
        if not os.path.exists(tp):
            continue
        shown = json.load(open(tp))
        for path in sorted(glob.glob(os.path.join(d, sub, "reviews_*.json"))):
            for r in json.load(open(path)):
                if r["id"] in shown:
                    res[(r["id"], shown[r["id"]]["prompt"])] = r
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="~/sim_video/data/train_v1")
    p.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_v3"))
    p.add_argument("--round", default="round3")
    a = p.parse_args()
    root = os.path.expanduser(a.root)
    lines = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(root, "manifest_mimicgen.jsonl"))}
    plan = json.load(open(os.path.join(a.dir, a.round, "plan.json")))
    res = results(a.dir)
    get = lambda i: res.get((i, lines[i]["prompt"]))  # noqa: E731
    records = []
    rep = {"template_pass": 0, "template_clips_covered": 0, "template_missing": [], "clip_pass": 0, "clip_fail": [],
           "clip_unreviewed": []}
    by_variant = {}
    for l in lines.values():
        by_variant.setdefault(l["template_variant"], []).append(l)
    for v, ids in plan["template"].items():
        rs = [get(i) for i in ids]
        if all(r is not None and r["result"] == "pass" for r in rs):
            l0 = lines[ids[0]]
            records.append({"scope": "template", "template_id": l0["template_id"], "template_variant": v,
                            "camera_family": "all", "reviewed_clip_ids": ids, "reviewer": REVIEWER, "verdict": "pass",
                            "note": f"{len(ids)} clips {HOW}; every statement of the prompt checked, including the "
                                    f"unmeasured items {l0['unmeasured']} and the review claims", "date": DATE})
            rep["template_pass"] += 1
            rep["template_clips_covered"] += sum(1 for l in by_variant[v] if not l["template_notes"])
        else:
            rep["template_missing"].append([v, len(by_variant[v]), [(i, (r or {}).get("result")) for i, r in
                                                                     zip(ids, rs) if r is None or r["result"] != "pass"]])
    for i in plan["clip"]:
        r = get(i)
        if r is None or r["result"] == "uncertain":
            rep["clip_unreviewed"].append([i, (r or {}).get("note")])
            continue
        records.append(C.clip_review(lines[i], REVIEWER, r["result"], f"{HOW}: {r['note']}", DATE))
        if r["result"] == "pass":
            rep["clip_pass"] += 1
        else:
            rep["clip_fail"].append([i, r["note"]])
    # a clip that a viewer judged "fail" for its CURRENT prompt gets a failing clip review even if a template review
    # covers its variant (v3: a covering review with verdict fail fails the clip); "uncertain" ones are listed
    in_clip = {r["id"] for r in records if r["scope"] == "clip"}
    rep["fail_overrides"], rep["uncertain_covered"] = [], []
    for (i, prompt), r in res.items():
        if i not in lines or lines[i]["prompt"] != prompt or i in in_clip:
            continue
        if r["result"] == "fail":
            records.append(C.clip_review(lines[i], REVIEWER, "fail", f"{HOW}: {r['note']}", DATE))
            rep["fail_overrides"].append([i, r["note"]])
        elif r["result"] == "uncertain":
            rep["uncertain_covered"].append([i, r["note"]])
    out = os.path.join(root, "reviews_mimicgen.jsonl")
    with open(out + ".tmp", "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in records))
    os.replace(out + ".tmp", out)
    print(json.dumps(rep, indent=1))
    print("wrote", out, len(records), "records")


if __name__ == "__main__":
    main()
