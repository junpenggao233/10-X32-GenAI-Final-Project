"""Real-data test of simclip v2 + check_dataset v2 on 4 MimicGen episodes (5 clips: Stack has both cameras).

1. Render the clips with simclip v2 (skipped if ID.json exists, unless --rerender) into OUT/mimicgen/<camera>/.
2. Build v2 manifest lines with claims (and visual reviews where the text needs one) -> OUT/manifest_test.jsonl.
3. Run the checker: all 5 must pass; quota mimicgen=3 must select coffee (1) + both Stack cameras (2);
   quota mimicgen=2 must fail (exit 1). A copy with the Stack agentview clip moved to 'val' must fail both Stack
   clips (episode in two splits). Mutated real lines (wrong object, TODO, empty facts, prompt != scene + action)
   must fail.
4. Report contact distances and penetration (audit H5): per clip, the deepest contact over the clip, the number of
   frames deeper than 3 mm split into interpolated / recorded-sample frames, and the same measure on the recorded
   states inside the clip window (no interpolation).

Run:
    cd ~/sim_video/data/simclip_v2 && MUJOCO_GL=egl nice -n 10 ~/sim_video/.venv/bin/python tests/test_real_clips.py
"""
import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys

import h5py
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V2)
import simclip  # noqa: E402
import check_dataset as cd  # noqa: E402

DATA = os.path.expanduser("~/sim_video/data/mimicgen")
SCENE_TEXT = {  # the fixed scene sentences of mimicgen_pipeline/mimicgen_clips.py
    "threequarter": "A white robot arm on a black stand works at a white table in a gray room with a wooden floor. "
                    "The camera is fixed at the front right of the table.",
    "agentview": "A white robot arm reaches over a white table in a gray room with a wooden floor. "
                 "The camera is fixed in front of the table and looks down at it.",
}
STACK_ACTION = "The robot arm grasps the small red cube, lifts it, and places it on top of the green cube."
STACK_CLAIMS = [{"type": "grasp", "object": "cubeA_main", "target": None},
                {"type": "lift", "object": "cubeA_main", "target": None},
                {"type": "place_on", "object": "cubeA_main", "target": "cubeB_main"}]
JOBS = [
    dict(task="stack_d0", hdf5="core/stack_d0.hdf5", demo="demo_1", camera="threequarter", split="train",
         action=STACK_ACTION, claims=STACK_CLAIMS),
    dict(task="stack_d0", hdf5="core/stack_d0.hdf5", demo="demo_1", camera="agentview", split="train",
         action=STACK_ACTION, claims=STACK_CLAIMS),
    dict(task="coffee", hdf5="source/coffee.hdf5", demo="demo_0", camera="threequarter", split="train",
         action="The robot arm lowers a small coffee pod into the pod holder of the coffee machine, releases it, "
                "and closes the lid over the holder.",
         claims=[{"type": "insert", "object": "coffee_pod_main", "target": "coffee_machine_pod_holder_cup_body_root"},
                 {"type": "release", "object": "coffee_pod_main", "target": None},
                 {"type": "close", "object": "coffee_machine_lid_main", "target": None}]),  # joint named by its body
    dict(task="hammer_cleanup", hdf5="source/hammer_cleanup.hdf5", demo="demo_0", camera="threequarter", split="val",
         action="The robot arm lowers the hammer into the open drawer, lets go of it, and pushes the drawer until "
                "it is closed.",
         claims=[{"type": "in", "object": "hammer_root", "target": "CabinetObject_drawer_link"},
                 {"type": "release", "object": "hammer_root", "target": None},
                 {"type": "close", "object": "CabinetObject_drawer_link", "target": "CabinetObject_goal_slidey"}]),
    dict(task="kitchen", hdf5="source/kitchen.hdf5", demo="demo_0", camera="threequarter", split="test",
         action="The robot arm slides the gray pot onto the red mat, lets go of it, lifts the gripper, and presses "
                "the black round button next to the stove.",
         claims=[{"type": "moves", "object": "PotObject_root", "target": None},
                 {"type": "release", "object": "PotObject_root", "target": None},
                 {"type": "press", "object": "Button1_switch", "target": None}]),
]
# Visual reviews (filled after looking at the rendered sheets; see VISUAL_REVIEW_NOTE in the report).
REVIEWS = json.load(open(os.path.join(HERE, "real_clip_reviews.json"))) if os.path.exists(
    os.path.join(HERE, "real_clip_reviews.json")) else {}


def clip_id(job):
    return f"mimicgen_{job['task']}_{job['demo']}_{job['camera']}".lower()


def episode_key(job):
    return f"mimicgen/{job['hdf5'][:-5]}/{job['demo']}"


def load_episode(job):
    with h5py.File(os.path.join(DATA, job["hdf5"]), "r") as f:
        hz = simclip.control_hz_from_env_args(f["data"].attrs["env_args"])
        xml = f["data"][job["demo"]].attrs["model_file"]
        states = f["data"][job["demo"]]["states"][:]
    return xml, states, hz


def render_all(out, rerender):
    for job in JOBS:
        cid = clip_id(job)
        d = os.path.join(out, "mimicgen", job["camera"])
        if os.path.exists(os.path.join(d, cid + ".json")) and not rerender:
            continue
        xml, states, hz = load_episode(job)
        s = simclip.render_clip(xml, states, hz, job["camera"], d, cid)
        print(f"rendered {cid}: clip_start_s {s['clip_start_s']}", flush=True)


def sidecar(out, job):
    with open(os.path.join(out, "mimicgen", job["camera"], clip_id(job) + ".json")) as fh:
        return json.load(fh)


def build_manifest(out):
    lines = []
    for job in JOBS:
        cid = clip_id(job)
        lines.append(simclip.manifest_line_v2(  # penetration is judged by the checker runs below, not at build time
            out, f"mimicgen/{job['camera']}/{cid}.mp4", "mimicgen", job["task"], episode_key(job), job["split"],
            job["camera"], SCENE_TEXT[job["camera"]], job["action"], job["claims"], "test:hand_written",
            visual_review=REVIEWS.get(cid), extra={"hdf5": job["hdf5"], "demo": job["demo"]},
            max_penetration_mm=1e6))
    with open(os.path.join(out, "manifest_test.jsonl"), "w") as fh:
        fh.write("".join(json.dumps(l) + "\n" for l in lines))
    return lines


def run_checker(root, *args):
    r = subprocess.run([sys.executable, os.path.join(V2, "check_dataset.py"), "--root", root, *args],
                       capture_output=True, text=True)
    with open(os.path.join(root, "check_report.json")) as fh:
        return r.returncode, json.load(fh), r.stdout + r.stderr


def csv_rows(root, split):
    with open(os.path.join(root, f"metadata_{split}.csv")) as fh:
        return list(csv.DictReader(fh))


def replay_recorded(job, meta):
    """Deepest contact and penetrating samples (> 3 mm, objects in view) on the RECORDED states inside the window."""
    xml, states, hz = load_episode(job)
    model = simclip.load_model(xml)
    data = mujoco.MjData(model)
    idx = simclip.scene_index(model)
    qpos = states[:, 1:1 + model.nq]
    hidden = {n for n, o in meta["facts"]["objects"].items() if o["in_view_frac"] <= 0}
    start, end = meta["episode"]["clip_start_s"], meta["episode"]["clip_end_s"]
    i0, i1 = max(0, int(np.ceil(start * hz - 1e-9))), int(np.floor(end * hz + 1e-9))
    dmin, dpair, n_pen = None, None, 0
    for i in range(i0, i1 + 1):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        fc = simclip.frame_contacts(model, data, idx)
        obj_of = lambda b: idx["label"][idx["names"].index(b)] if idx["root_of"][idx["names"].index(b)] >= 0 else None  # noqa
        pens = [(k, d) for k, d in fc["penetrating"].items() if obj_of(k[0]) not in hidden and obj_of(k[1]) not in hidden]
        n_pen += bool(pens)
        for k, d in fc["touching"].items():
            if not ({obj_of(k[0]), obj_of(k[1])} & hidden) and (dmin is None or d < dmin):
                dmin, dpair = d, [i, *k]
    return i1 - i0 + 1, (None if dmin is None else round(dmin * 1000, 3)), dpair, n_pen


def penetration_table(out):
    rows = []
    for job in JOBS:
        meta = sidecar(out, job)
        f, fr = meta["facts"], meta["frames"]
        pen = set(f["penetration_frames"])
        interp = [k for k, v in enumerate(fr["interpolated"]) if v]
        n_states, rec_min, rec_pair, rec_pen = replay_recorded(job, meta)
        hidden = {n for n, o in f["objects"].items() if o["in_view_frac"] <= 0}
        deepest_vis = min((p for p in f["penetrations"] if p[4] not in hidden and p[5] not in hidden),
                          key=lambda p: p[3], default=None)
        rows.append({"id": clip_id(job), "min_contact_dist_mm": f["min_contact_dist_mm"],
                     "deepest_contact": f["deepest_contact"], "deepest_visible_penetration": deepest_vis,
                     "frames": len(fr["interpolated"]), "interpolated_frames": len(interp),
                     "penetration_frames": len(pen), "penetrating_interpolated": len(pen & set(interp)),
                     "penetrating_not_interpolated": len(pen - set(interp)),
                     "recorded_states_in_window": n_states, "recorded_min_dist_mm": rec_min,
                     "recorded_deepest_[state,body1,body2]": rec_pair, "recorded_states_penetrating": rec_pen})
    return rows


def grasp_sides(out):
    """Per object: frames with >= 2 gripper bodies touching (old rule), frames with both fingers touching (recomputed
    from the stored contacts), and frames inside facts grasp_s (must equal the both-finger count)."""
    left, right = {"gripper0_leftfinger", "gripper0_finger_joint1_tip"}, {"gripper0_rightfinger",
                                                                           "gripper0_finger_joint2_tip"}
    res = {}
    for job in JOBS:
        meta = sidecar(out, job)
        grip = set(meta["facts"]["gripper_bodies"])
        xml, _, _ = load_episode(job)
        model = simclip.load_model(xml)
        idx = simclip.scene_index(model)
        lab = dict(zip(idx["names"], idx["label"]))
        for obj, o in meta["facts"]["objects"].items():
            n_two = n_both = 0
            for frame in meta["contacts"]:
                touching = {b for b1, b2, _ in frame for b, x in ((b1, b2), (b2, b1)) if b in grip and lab.get(x) == obj}
                n_two += len(touching) >= 2
                n_both += bool(touching & left and touching & right)
            in_facts = sum(int(round((t1 - t0) * simclip.FPS)) + 1 for t0, t1 in o["grasp_s"])
            if n_two:
                res[f"{clip_id(job)}:{obj}"] = {"frames_2_bodies": n_two, "frames_both_fingers": n_both,
                                                "frames_in_grasp_s": in_facts}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.expanduser("~/sim_video/data/simclip_v2_test"))
    p.add_argument("--rerender", action="store_true")
    p.add_argument("--facts_only", action="store_true", help="render and print facts, no checks")
    p.add_argument("--max_penetration_mm", type=float, default=cd.MAX_PENETRATION_MM)
    a = p.parse_args()
    out = a.out
    render_all(out, a.rerender)
    if a.facts_only:
        for job in JOBS:
            meta = sidecar(out, job)
            print(clip_id(job), json.dumps({k: v for k, v in meta["facts"].items() if k != "penetrations"}))
        return 0
    failures = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            failures.append(msg)

    # (0) settled start on the hovering Stack demo (state 0 has both cubes 1 cm above the table)
    for job in JOBS[:2]:
        meta = sidecar(out, job)
        f = meta["facts"]
        check(f["settle_skip_s"] == 0.05 and abs(f["pad_start_s"] - 0.35) < 1e-9 and
              meta["frames"]["source_index"][0] == 1.0 and
              all("table" in f["objects"][c]["start_supports"] for c in ("cubeA_main", "cubeB_main")),
              f"{clip_id(job)}: padding holds settled state 1 (cubes on the table), settle_skip_s 0.05, pad 0.35 s")
    job3 = dict(JOBS[0], demo="demo_3")
    xml, states, hz = load_episode(job3)
    try:
        simclip.render_clip(xml, states, hz, "threequarter", os.path.join(out, "_never_written"), "stack_demo_3")
        check(False, "stack_d0 demo_3 (needs 0.05 s padding, arm moving) raises")
    except ValueError as e:
        check("padding would freeze a moving arm" in str(e), f"stack_d0 demo_3 raises: {str(e)[:150]}...")
    check(not os.path.exists(os.path.join(out, "_never_written")), "the refused demo wrote no files")
    v1 = os.path.expanduser("~/sim_video/data/simclip_test/mimicgen")
    if os.path.isdir(v1):
        same = {}
        for job in JOBS:
            p1 = os.path.join(v1, clip_id(job) + ".mp4")
            if os.path.exists(p1):
                with open(p1, "rb") as f1, open(os.path.join(out, "mimicgen", job["camera"], clip_id(job) + ".mp4"),
                                                  "rb") as f2:
                    same[clip_id(job)] = f1.read() == f2.read()
        check(same == {"mimicgen_stack_d0_demo_1_threequarter": False, "mimicgen_coffee_demo_0_threequarter": True,
                       "mimicgen_hammer_cleanup_demo_0_threequarter": True,
                       "mimicgen_kitchen_demo_0_threequarter": True},
              f"MP4 identical to v1 (only Stack changes: settled padding): {same}")
    lines = build_manifest(out)
    # (a) all clips pass with the default checker settings (10 mm penetration rule); per-split CSVs
    code, rep, txt = run_checker(out)
    st = {e["id"]: e["status"] for e in rep["entries"]}
    check(code == 0 and all(v == "pass" for v in st.values()) and len(st) == 5,
          f"all 5 real clips pass with the default checker: {st}")
    lim = str(a.max_penetration_mm)
    for e in rep["entries"]:
        if e["status"] != "pass":
            print("   ", e["id"], e["reasons"], e["needs_review"])
    check([len(csv_rows(out, s)) for s in cd.SPLITS] == [3, 1, 1], "metadata_train/val/test.csv have 3/1/1 rows")
    check(all(e["format"].get("fps") == "24/1" and e["format"].get("frames_decoded") == 121 for e in rep["entries"]),
          "format: exact 24/1 fps and 121 decoded frames for all clips")
    reviewed = sorted(e["id"] for e in rep["entries"] if e["needs_review"])
    check(reviewed == sorted(REVIEWS), f"clips that needed (and got) a visual review: {reviewed}")
    # (b) quotas
    code, rep, txt = run_checker(out, "--max_penetration_mm", lim, "--quota", "mimicgen=3")
    sel = sorted(e["id"] for e in rep["entries"] if e["selected_train"])
    check(code == 0 and len(sel) == 3 and sum("stack" in s for s in sel) == 2, f"quota mimicgen=3 selects {sel}")
    code, rep, txt = run_checker(out, "--max_penetration_mm", lim, "--quota", "mimicgen=1")
    sel = sorted(e["id"] for e in rep["entries"] if e["selected_train"])
    check(code == 0 and sel == ["mimicgen_coffee_demo_0_threequarter"],
          f"quota mimicgen=1 skips the 2-camera Stack episode and selects {sel}")
    code, rep, txt = run_checker(out, "--max_penetration_mm", lim, "--quota", "mimicgen=4")
    check(code == 1 and rep["quota_errors"] and not os.path.exists(os.path.join(out, "metadata_train.csv.tmp")),
          f"quota mimicgen=4 is impossible -> exit {code}: {rep['quota_errors']}")
    run_checker(out, "--max_penetration_mm", lim)  # leave the plain export in place
    # (c) the same episode in two splits
    leak = os.path.join(out, "_leak_case")
    shutil.rmtree(leak, ignore_errors=True)
    shutil.copytree(os.path.join(out, "mimicgen"), os.path.join(leak, "mimicgen"))
    with open(os.path.join(leak, "manifest_leak.jsonl"), "w") as fh:
        for l in lines:
            l = dict(l)
            if l["id"] == "mimicgen_stack_d0_demo_1_agentview":
                l["split"] = "val"
            fh.write(json.dumps(l) + "\n")
    code, rep, txt = run_checker(leak, "--max_penetration_mm", lim)
    st = {e["id"]: e["status"] for e in rep["entries"]}
    check(st["mimicgen_stack_d0_demo_1_threequarter"] == "fail" and st["mimicgen_stack_d0_demo_1_agentview"] == "fail"
          and sum(v == "pass" for v in st.values()) == 3 and "mimicgen/core/stack_d0/demo_1" in rep["split_conflicts"],
          f"episode in train and val -> both Stack clips fail: {st}")
    check(not any("stack" in r["video"] for s in cd.SPLITS for r in csv_rows(leak, s)), "no Stack clip exported")
    shutil.rmtree(leak)
    # (d) mutated real lines
    base = lines[0]
    muts = {"claim about the wrong object (lift green cube)": ("claims", [{"type": "lift", "object": "cubeB_main",
                                                                           "target": None}], "rise_cm"),
            "claim about a non-existent object": ("claims", [{"type": "grasp", "object": "cube_red", "target": None}],
                                                  "not a free object"),
            "prompt TODO": ("prompt", "TODO", "placeholder"), "facts {}": ("facts", {}, "facts is empty"),
            "facts null": ("facts", None, "facts missing"),
            "prompt != scene + action": ("prompt", base["scene_text"] + " The robot arm lifts the green cube.",
                                         "prompt != scene_text")}
    for name, (field, value, why) in muts.items():
        l = copy.deepcopy(base)
        l[field] = value
        prob, rev, _ = cd.validate_line(l, a.max_penetration_mm)
        check(cd.status_of(prob, rev, l) == "fail" and any(why in x for x in prob), f"mutation fails: {name}")
    # (e) measurements
    print("\nPENETRATION (audit H5): dist < -3 mm; objects never in view ignored")
    for r in penetration_table(out):
        print(json.dumps(r))
    g = grasp_sides(out)
    print("\nGRASP FRAMES: >= 2 gripper bodies (old rule) / both fingers (new rule) / in facts grasp_s")
    print(json.dumps(g, indent=1))
    check(all(v["frames_both_fingers"] == v["frames_in_grasp_s"] for v in g.values()),
          "grasp_s = frames where both Panda fingers touch the object")
    print(f"\n{'ALL REAL-CLIP CHECKS PASSED' if not failures else f'{len(failures)} FAILURES'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
