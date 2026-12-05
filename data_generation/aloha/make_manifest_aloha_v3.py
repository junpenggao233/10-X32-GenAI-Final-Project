"""Rewrite ~/sim_video/data/train_v1/manifest_aloha.jsonl in manifest schema 3 (check_dataset v3) and write the ALOHA
review records. Videos and ID.json sidecars are final (simclip v2); nothing is rendered here.

Per line (check_dataset.make_line): template_id, template_variant (one exact action text), variant_conditions,
unmeasured, v3 claims. Scripted clips: the success of the episode is checked on the RENDERED window (audit M7): the
conditions below are evaluated on the clip's own facts (frame 0 and frame 120 = the clip end), stored in the line as
`selection_evidence` and, where the condition language allows, as variant_conditions that the checker evaluates again.
A clip that fails them is not written (reported instead).

  transfer_cube  start: the cube touches only the table (start_supports == ["table"]);
                 end: the cube touches exactly the two left fingers (end_supports == both left finger bodies, so no
                 right finger and no table), grasped in the last frame (held_at_end), center height >= 0.10 m
  insertion      start: peg and socket touch only the table;
                 end: both grasped in the last frame (held_at_end), peg touches the socket body (insert claim:
                 the socket body includes its inner 'pin' geom), both centers >= 0.05 m (off the table), and the
                 peg-socket center distance <= 0.11 m (peg tip >= 1 cm inside the socket; computed here from
                 end_pos_m, the condition language has no distance test)

Reviews: template reviews (scripted, >= 5 viewed clips covering both cameras per variant) and clip reviews (every human
clip, bound to prompt_sha1 + video_sha1) are appended to ROOT/reviews.jsonl under an exclusive lock on
ROOT/reviews.jsonl.lock (fcntl.flock); a record already present is not appended again. A copy of our records is kept
in ~/sim_video/data/aloha/reviews_aloha.jsonl. Only clips listed in VIEWED_SCRIPTED were viewed and are recorded.

Usage: ~/sim_video/.venv/bin/python make_manifest_aloha_v3.py [--dry] [--no-reviews]
"""
import argparse
import fcntl
import glob
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/sim_video/data/train_v1")
MANIFEST = os.path.join(ROOT, "manifest_aloha.jsonl")
REVIEWS = os.path.join(ROOT, "reviews.jsonl")
REVIEWS_COPY = os.path.expanduser("~/sim_video/data/aloha/reviews_aloha.jsonl")
HUMAN_LIST = os.path.expanduser("~/sim_video/data/aloha/human_list.json")
# checker 3.0: the version that built the released ALOHA manifest (3.1 changes only the open/close tolerance)
CHECKER = os.path.join(HERE, "..", "checker", "v3_0", "check_dataset.py")
REVIEWER = "aloha-agent"
DATE = "2026-11-19"
SPLIT = "train"
MADE_BY = ("aloha-agent: one action text per template variant (make_manifest_aloha_v3.py), written after viewing the "
           "clips; human clips: one checked text per episode (human_list.py)")
LEFT = ["vx300s_left/left_finger_link", "vx300s_left/right_finger_link"]

spec = importlib.util.spec_from_file_location("check_dataset_v3", CHECKER)
CD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CD)
assert CD.MANIFEST_SCHEMA == 3

SCENE = {
    "top": "Two light gray robot arms reach in from the left and right sides over a flat dark gray table, seen from "
           "directly above, with plain black all around the table. The camera is fixed, looking straight down at the "
           "table.",
    "angle": "Two light gray robot arms are mounted on the left and right sides of a flat dark gray table, with a "
             "plain black background. The camera is fixed in front of the table, looking down at it at an angle.",
}

C = lambda t, o, tgt=None: {"type": t, "object": o, "target": tgt}
FACT = lambda path, op, value: {"type": "fact", "path": path, "op": op, "value": value}
VARIANTS = {
    ("aloha/scripted/transfer_cube", "handover_left_holds_at_end"): {
        "action": "The right arm grasps the red cube, lifts it and carries it above the middle of the table, where it "
                  "hands the cube over to the left arm. The left arm then moves back to the left, still holding the "
                  "red cube, while the right arm moves away to the right.",
        "claims": [C("grasp", "box"), C("lift", "box"), C("moves", "box"), C("held_at_end", "box")],
        "conditions": [dict(C("held_at_end", "box"), expect=True),
                       FACT("objects.box.start_supports", "==", ["table"]),
                       FACT("objects.box.end_supports", "==", LEFT),
                       FACT("objects.box.end_pos_m.2", ">=", 0.10)],
    },
    ("aloha/scripted/insertion", "insert_both_held_at_end"): {
        "action": "The left arm lowers its open gripper around the blue socket and the right arm lowers its open "
                  "gripper around the red peg, and both grippers grasp them. The two arms lift the socket and the peg "
                  "off the table and bring them together above the middle of the table, and the right arm inserts the "
                  "red peg into the blue socket while both grippers still hold them.",
        "claims": [C("grasp", "socket"), C("grasp", "peg"), C("lift", "socket"), C("lift", "peg"),
                   C("moves", "socket"), C("moves", "peg"), C("held_at_end", "socket"), C("held_at_end", "peg"),
                   C("insert", "peg", "socket")],
        "conditions": [dict(C("held_at_end", "socket"), expect=True), dict(C("held_at_end", "peg"), expect=True),
                       dict(C("insert", "peg", "socket"), expect=True),
                       FACT("objects.peg.start_supports", "==", ["table"]),
                       FACT("objects.socket.start_supports", "==", ["table"]),
                       FACT("objects.peg.end_pos_m.2", ">=", 0.05), FACT("objects.socket.end_pos_m.2", ">=", 0.05)],
    },
}
NOTE = {  # free text for unmeasured items (item name: text); items are taken from the checker's scan
    "handover": "handover: the right arm hands the cube to the left arm (grasp facts do not name the hand)",
    "actor": "actor: which arm grasps, holds, inserts or moves (grasp facts do not name the hand)",
    "robot_motion": "robot_motion: motions of the arms themselves (reaching in, lowering the grippers, moving back "
                    "or away)",
    "direction": "direction: left, right, middle, together, sides",
    "vertical": "vertical: above, over, down",
    "appearance": "appearance: colours and shapes of the arms, table, background and objects",
    "camera_view": "camera_view: fixed camera, top-down or front view",
    "scene_layout": "scene_layout: around",
    "order": "order: while, then (human clips)",
    "open_state": "open_state: 'its open gripper' before the grasp",
    "mount": "mount: the arms are mounted on the left and right sides of the table",
}
# Clips whose videos were viewed (decoded MP4 frames, every 5th frame for scripted and every 10th frame for human
# clips, plus the 8-frame sheets) and found to match the action text.
VIEWED_SCRIPTED = {
    ("aloha/scripted/transfer_cube", "handover_left_holds_at_end"): [
        "aloha_transfer_cube_scripted_000_top", "aloha_transfer_cube_scripted_000_angle",
        "aloha_transfer_cube_scripted_017_top", "aloha_transfer_cube_scripted_023_angle",
        "aloha_transfer_cube_scripted_041_top", "aloha_transfer_cube_scripted_062_angle"],
    ("aloha/scripted/insertion", "insert_both_held_at_end"): [
        "aloha_insertion_scripted_000_top", "aloha_insertion_scripted_000_angle",
        "aloha_insertion_scripted_019_top", "aloha_insertion_scripted_025_angle",
        "aloha_insertion_scripted_047_top", "aloha_insertion_scripted_067_angle"],
}
TEMPLATE_NOTE = {
    "aloha/scripted/transfer_cube": "viewed every 5th decoded frame of 6 videos (3 top, 3 angle) and the sheets of 10 "
                                    "more: the right arm grasps the cube on the table, lifts it above the middle, the "
                                    "left gripper closes on it while the right gripper opens (handover, a one-frame "
                                    "contact gap in some clips), the left arm moves back left holding the cube, the "
                                    "right arm moves away right; directions, actors and the handover match",
    "aloha/scripted/insertion": "viewed every 5th decoded frame of 6 videos (3 top, 3 angle) and the sheets of 10 "
                                "more: left gripper descends around the blue socket, right gripper around the red peg, "
                                "both grasp and lift them, bring them together above the middle, the red peg enters the "
                                "blue socket and both stay held to the end; actors, directions and insertion match",
}


def human_note(e, text):
    end = "lets go and stays next to the cube" if text.endswith("and lets go, leaving the red cube held by the left " \
                                                                  "arm.") else "moves back to the right"
    return (f"viewed every 10th decoded frame and the 8-frame sheet of episode {e}: the right gripper closes on the red "
            f"cube on the table, lifts and carries it toward the left arm, the left gripper opens and closes on it, "
            f"the right gripper opens and {end}, the left arm holds the cube at the end; matches the action text")


def unmeasured_for(prompts, claims, no_state):
    items = set()
    for p in prompts:
        if no_state:
            items |= {d["item"] for d in CD.scan_prompt(p)}
        else:
            items |= set(CD.scan_report(p, claims)["uncovered_items"])
    return [NOTE.get(i, i) for i in sorted(items)]


def selection_evidence(task, facts):
    o = facts["objects"]
    if task == "transfer_cube":
        b = o["box"]
        ev = {"box_start_supports": b["start_supports"], "box_end_supports": b["end_supports"],
              "box_end_z_m": b["end_pos_m"][2], "box_grasp_s": b["grasp_s"]}
        ok = (b["start_supports"] == ["table"] and b["end_supports"] == LEFT and b["end_pos_m"][2] >= 0.10
              and bool(b["grasp_s"]) and abs(b["grasp_s"][-1][1] - 5.0) < 1e-6)
    else:
        p, s = o["peg"], o["socket"]
        dist = math.dist(p["end_pos_m"], s["end_pos_m"])
        ev = {"peg_start_supports": p["start_supports"], "socket_start_supports": s["start_supports"],
              "peg_end_supports": p["end_supports"], "socket_end_supports": s["end_supports"],
              "peg_socket_end_center_distance_m": round(dist, 4), "peg_end_z_m": p["end_pos_m"][2],
              "socket_end_z_m": s["end_pos_m"][2]}
        held = all(bool(x["grasp_s"]) and abs(x["grasp_s"][-1][1] - 5.0) < 1e-6 for x in (p, s))
        ok = (p["start_supports"] == ["table"] and s["start_supports"] == ["table"] and "socket" in p["end_supports"]
              and "table" not in p["end_supports"] and "table" not in s["end_supports"] and held and dist <= 0.11
              and p["end_pos_m"][2] >= 0.05 and s["end_pos_m"][2] >= 0.05)
    return {"evaluated_on": "the rendered clip (ID.json facts: frame 0 and frame 120 = clip end, contacts <= 1 mm)",
            "pass": bool(ok), **ev}


def build_lines(human_texts):
    lines, skipped, results = [], [], {}
    variant_prompts = {}
    metas = []
    for jpath in sorted(glob.glob(os.path.join(ROOT, "aloha", "*", "*.json"))):
        with open(jpath) as fh:
            meta = json.load(fh)
        if "aloha" in meta:
            metas.append(meta)
    # variant of each clip and the prompts of each variant (for the unmeasured list)
    plan = []
    for meta in metas:
        al, cam = meta["aloha"], meta["video"]["camera"]
        if al["source"] == "aloha_scripted":
            key = next(k for k in VARIANTS if k[0] == f"aloha/scripted/{al['task']}")
            action, claims = VARIANTS[key]["action"], VARIANTS[key]["claims"]
        else:
            action = human_texts[al["episode"]]
            var = "release_lets_go" if action.endswith("and lets go, leaving the red cube held by the left arm.") \
                else "release_moves_back"
            key, claims = ("aloha/human/transfer_cube", var), []
        plan.append((meta, key, action, claims))
        variant_prompts.setdefault(key, set()).add(f"{SCENE[cam]} {action}")
    unmeasured = {k: unmeasured_for(ps, VARIANTS.get(k, {}).get("claims", []), k[0].startswith("aloha/human"))
                  for k, ps in variant_prompts.items()}
    for meta, key, action, claims in plan:
        al, cam, cid = meta["aloha"], meta["video"]["camera"], meta["id"]
        scripted = al["source"] == "aloha_scripted"
        extra = {"episode_index": al["episode"], "clip_end_s": meta["episode"]["clip_end_s"],
                 "control_hz": meta["episode"]["control_hz"], "events_source_episode": al["events"],
                 "window_rule": al["window_rule"]}
        if scripted:
            sel = selection_evidence(al["task"], meta["facts"])
            if not sel["pass"]:
                skipped.append((cid, "rendered-window success conditions fail", sel))
                continue
            extra.update({"seed": al["seed"], "states": al["states"], "mujoco_version_sim": al["mujoco_version_sim"],
                          "dm_control_version_sim": al["dm_control_version_sim"],
                          "camera_fovy_deg": al["camera_fovy_deg"], "selection_evidence": sel})
        else:
            extra.update({"states": "none (human teleoperation video; the 14 joint values chose the window)",
                          "hf_dataset": al["hf_dataset"], "hf_revision": al["hf_revision"]})
        kind = "scripted" if scripted else "human"
        fields = {"id": cid, "video": os.path.join("aloha", cam, cid + ".mp4"), "source": al["source"],
                  "task": al["task"], "episode_key": f"aloha/{al['task']}/{kind}/episode_{al['episode']:03d}",
                  "split": SPLIT, "camera": cam, "evidence_type": "sim_state" if scripted else "no_state",
                  "scene_text": SCENE[cam], "action_text": action, "claims": claims, "prompt_made_by": MADE_BY,
                  "template_id": key[0], "template_variant": key[1],
                  "variant_conditions": VARIANTS[key]["conditions"] if scripted else [],
                  "unmeasured": unmeasured[key], **extra}
        if not scripted:
            fields["clip_start_s"] = round(meta["episode"]["clip_start_s"], 3)
        line, res = CD.make_line(ROOT, fields)
        results[cid] = res
        if res["problems"]:
            skipped.append((cid, "make_line problems", res["problems"][:3]))
            continue
        if scripted and res["conditions_ok"] is not True:
            skipped.append((cid, "variant conditions do not hold", res["conditions"]))
            continue
        lines.append(line)
    return lines, skipped, results, unmeasured


def review_records(lines, human_texts):
    by_id = {l["id"]: l for l in lines}
    recs = []
    for (tid, var), ids in VIEWED_SCRIPTED.items():
        ok = [i for i in ids if i in by_id]
        if len(ok) != len(ids):
            raise SystemExit(f"reviewed clips missing from the manifest: {sorted(set(ids) - set(ok))}")
        recs.append({"scope": "template", "template_id": tid, "template_variant": var, "camera_family": "all",
                     "reviewed_clip_ids": ids, "reviewer": REVIEWER, "verdict": "pass", "note": TEMPLATE_NOTE[tid],
                     "date": DATE})
    for l in lines:
        if l["evidence_type"] == "no_state":
            recs.append(CD.clip_review(l, REVIEWER, "pass", human_note(l["episode_index"], l["action_text"]), DATE))
    return recs


def append_reviews(recs):
    """Append records not yet present to ROOT/reviews.jsonl under an exclusive lock (other writers append too)."""
    with open(REVIEWS + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            have = set()
            if os.path.exists(REVIEWS):
                with open(REVIEWS) as fh:
                    have = {CD.canon(json.loads(x)) for x in fh if x.strip()}
            new = [r for r in recs if CD.canon(r) not in have]
            with open(REVIEWS, "a") as fh:
                for r in new:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    os.makedirs(os.path.dirname(REVIEWS_COPY), exist_ok=True)
    with open(REVIEWS_COPY, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return len(new)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry", action="store_true", help="build and check the lines, write nothing")
    p.add_argument("--no-reviews", action="store_true")
    a = p.parse_args()
    with open(HUMAN_LIST) as fh:
        human_texts = {r["episode"]: r["action_text"] for r in json.load(fh) if "action_text" in r}
    lines, skipped, results, unmeasured = build_lines(human_texts)
    by = {}
    for l in lines:
        k = (l["template_id"], l["template_variant"], l["camera"])
        by[k] = by.get(k, 0) + 1
    print(f"{len(lines)} lines, {len(skipped)} not written")
    for k, n in sorted(by.items()):
        print("  ", k, n)
    for k, u in unmeasured.items():
        print("unmeasured", k, [x.split(':')[0] for x in u])
    for s in skipped[:20]:
        print("NOT WRITTEN", s)
    if a.dry:
        return
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as fh:
        for l in lines:
            fh.write(json.dumps(l) + "\n")
    os.replace(tmp, MANIFEST)
    print("wrote", MANIFEST)
    if not a.no_reviews:
        recs = review_records(lines, human_texts)
        n = append_reviews(recs)
        print(f"reviews: {len(recs)} records ({n} newly appended to {REVIEWS}); copy {REVIEWS_COPY}")


if __name__ == "__main__":
    main()
