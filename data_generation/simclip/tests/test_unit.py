"""Unit tests for simclip v2 and check_dataset v2: the audit's failure cases, on small synthetic scenes and manifests.

Run: cd ~/sim_video/data/simclip_v2 && MUJOCO_GL=egl nice -n 10 ~/sim_video/.venv/bin/python tests/test_unit.py
Every test_* function is also pytest-compatible. Temporary files go to a fresh temporary folder that is removed.
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import simclip  # noqa: E402
import check_dataset as cd  # noqa: E402

DT = 1.0 / 24


# ----------------------------------------------------------------------------------------------- contacts (H3)
TWO_SPHERES = """<mujoco><worldbody>
  <body name="{grip}" pos="0 0 0.5"><geom type="sphere" size="0.05" margin="0.05"/></body>
  <body name="ball" pos="{x} 0 0.5"><freejoint/><geom type="sphere" size="0.05" margin="0.05"/></body>
</worldbody></mujoco>"""


def contacts_for(x, grip="gripper0_finger"):
    m = mujoco.MjModel.from_xml_string(TWO_SPHERES.format(x=x, grip=grip))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    idx = simclip.scene_index(m)
    return m, d, idx, simclip.frame_contacts(m, d, idx)


def test_inactive_candidate_3cm_is_not_touching():
    m, d, idx, fc = contacts_for(0.13)  # surface gap 0.13 - 2 * 0.05 = 0.03 m
    assert d.ncon == 1 and abs(d.contact.dist[0] - 0.03) < 1e-9, "MuJoCo should report one candidate at 3 cm"
    ball = idx["roots"][0]
    assert ball not in fc["touch"] and ball not in fc["supports"] and not fc["touching"]
    assert abs(fc["min_dist"] - 0.03) < 1e-9


def test_touching_within_tolerance_and_penetration():
    _, _, idx, fc = contacts_for(0.1005)  # gap 0.5 mm <= 1 mm
    assert fc["touch"][idx["roots"][0]] == {"gripper0_finger"}
    _, _, idx, fc = contacts_for(0.096)  # overlap 4 mm
    assert fc["min_dist"] < -0.003 and fc["touch"][idx["roots"][0]] == {"gripper0_finger"}


def test_gripper_prefixes_never_match_inside_names():
    for name in ("drawer_handle", "coffee_machine_cupppp_cup_handle_root", "CabinetObject_drawer_handle",
                 "robot0_link7", "mount0_base"):
        assert not simclip.is_gripper_body(name, simclip.GRIPPER_PREFIXES), name
    for name in ("gripper0_leftfinger", "gripper0_finger_joint1_tip", "robot0_right_hand"):
        assert simclip.is_gripper_body(name, simclip.GRIPPER_PREFIXES), name
    assert not simclip.is_gripper_body("drawer_handle", ("hand",))  # v1's word, now a prefix
    for grip in ("drawer_handle", "coffee_machine_cupppp_cup_handle_root"):
        _, _, idx, fc = contacts_for(0.1005, grip=grip)  # a non-gripper body touching the ball
        ball = idx["roots"][0]
        assert ball not in fc["touch"], grip
        assert fc["supports"][ball] == {grip}, "static bodies appear in supports by body name"


PARTS = """<mujoco><worldbody>
  <body name="machine_root" pos="0 0 0.5"><freejoint/><geom type="box" size="0.1 0.1 0.1"/>
    <body name="machine_lid_main" pos="0 0 0.12"><joint name="lid_joint0" type="hinge" axis="0 1 0" range="0 2"/>
      <geom type="box" size="0.1 0.1 0.02"/></body></body>
  <body name="pod" pos="0 0 0.6895"><freejoint/><geom type="sphere" size="0.05"/></body>
</worldbody></mujoco>"""


def test_supports_name_parts_and_their_object():
    m = mujoco.MjModel.from_xml_string(PARTS)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    idx = simclip.scene_index(m)
    fc = simclip.frame_contacts(m, d, idx)
    pod = [b for b in idx["roots"] if idx["names"][b] == "pod"][0]
    assert fc["supports"][pod] == {"machine_lid_main", "machine_root"}, fc["supports"]
    assert fc["pairs"] == {("machine_root", "pod")}
    assert [n for _, n in idx["arts"]] == ["lid_joint0"]


# ----------------------------------------------------------------------------------------------- facts
def synthetic_track(T=121):
    """Blue cube grasped (two finger bodies) at frames 30-80, raised and set on the red cube; a drawer closes.
    A third object stays 10 m away (never in view)."""
    red = [[0.0, 0.0, 0.82]] * T
    blue, touch_blue = [], []
    for k in range(T):
        a = min(1.0, max(0.0, (k - 30) / 40))
        x, z = 0.1 * (1 - a), 0.82 + 0.05 * a + 0.04 * np.sin(np.pi * a)
        blue.append([x, 0.0, z])
        touch_blue.append({"gripper0_leftfinger", "gripper0_rightfinger"} if 30 <= k <= 80 else
                          ({"gripper0_leftfinger"} if k == 81 else set()))
    far = [[10.0, 10.0, 5.0]] * T
    sup0 = {"red": {"table"}, "blue": {"table"}, "far": {"world"}}
    supE = {"red": {"table", "blue"}, "blue": {"red"}, "far": {"world"}}
    drawer = [0.0 if k < 40 else (-0.1 if k > 60 else -0.1 * (k - 40) / 20) for k in range(T)]
    door = [0.5 + 0.001 * np.sin(k) for k in range(T)]  # stays open (jitter 1 mrad)
    return {"pos": {"red": red, "blue": blue, "far": far},
            "touch": {"red": [set()] * T, "blue": touch_blue, "far": [set()] * T},
            "in_view": {"red": [True] * T, "blue": [True] * T, "far": [False] * T},
            "art": {"drawer_slide": drawer, "door_hinge": door},
            "art_info": {"drawer_slide": {"type": "slide", "body": "drawer_link", "root": None, "range": [-0.2, 0.0]},
                         "door_hinge": {"type": "hinge", "body": "door_link", "root": None, "range": None}},
            "supports": [sup0] + [{}] * (T - 2) + [supE],
            "pairs": [set()] + [set()] * (T - 2) + [{("blue", "red")}],
            "min_dist": [-0.0005] * T, "min_pair": [("blue", "red")] * T, "penetrating": [{}] * T,
            "support_pos": {0: {"table": [0.0, 0.0, 0.775], "world": [0.0, 0.0, 0.0]},
                            -1: {"table": [0.0, 0.0, 0.775], "world": [0.0, 0.0, 0.0]}},
            "object_of_body": {"red": "red", "blue": "blue", "far": "far"},
            "gripper_bodies": ["gripper0_leftfinger", "gripper0_rightfinger", "robot0_right_hand"]}


def synthetic_facts():
    return simclip.compute_facts(synthetic_track(), DT, 0.0)


def test_facts_fields():
    f = synthetic_facts()
    b = f["objects"]["blue"]
    assert b["grasp_s"] == [[round(30 * DT, 3), round(80 * DT, 3)]]
    assert b["touch_s"] == [[round(30 * DT, 3), round(81 * DT, 3)]] == b["gripper_contact_s"]
    assert b["end_supports"] == ["red"] and f["objects"]["red"]["end_supports"] == ["blue", "table"]
    assert f["end_object_contacts"] == [["blue", "red"]] and f["start_object_contacts"] == []
    a = f["articulations"]["drawer_slide"]
    assert a["range"] == [-0.2, 0.0] and abs(a["change"] + 0.1) < 1e-9
    assert a["move_s"] == [[round(40 * DT, 3), round(60 * DT, 3)]]
    assert f["objects"]["far"]["in_view_frac"] == 0.0
    assert f["min_contact_dist_mm"] == -0.5 and f["penetration_frames"] == [] and f["penetrations"] == []
    assert f["start_support_pos_m"]["table"] == [0.0, 0.0, 0.775]
    assert cd.facts_problems(f) == []
    tr = synthetic_track()
    tr["penetrating"] = [{}] * 10 + [{("blue", "red"): -0.004}] + [{("far", "world"): -0.5}] + [{}] * 109
    f = simclip.compute_facts(tr, DT, 0.0)
    assert f["penetrations"] == [[10, "blue", "red", -4.0, "blue", "red"], [11, "far", "world", -500.0, "far", None]]
    assert f["penetration_frames"] == [10], "the parked object 'far' (never in view) is ignored"


def test_rise_catches_lower_then_raise():
    tr = synthetic_track()
    tr["pos"]["red"] = [[0.0, 0.0, 0.82 - 0.03 * min(k, 40) / 40 + 0.025 * max(0, k - 60) / 60] for k in range(121)]
    o = simclip.compute_facts(tr, DT, 0.0)["objects"]["red"]
    assert o["lift_cm"] == 0.0 and abs(o["rise_cm"] - 2.5) < 0.01


# ----------------------------------------------------------------------------------------------- manifest lines
SCENE = "A robot arm works at a white table."
ACTION = "The robot arm grasps the blue cube, lifts it, and places it on top of the red cube."


def good_line(facts=None):
    claims = [{"type": "grasp", "object": "blue", "target": None},
              {"type": "lift", "object": "blue", "target": None},
              {"type": "place_on", "object": "blue", "target": "red"}]
    return {"schema_version": 2, "id": "synthetic_0", "video": "clips/synthetic_0.mp4", "source": "synthetic",
            "task": "stack", "episode_key": "synthetic/stack/demo_0", "split": "train", "camera": "threequarter",
            "clip_start_s": 0.0, "evidence_type": "sim_state", "facts": facts or synthetic_facts(),
            "scene_text": SCENE, "action_text": ACTION, "prompt": SCENE + " " + ACTION, "claims": claims,
            "prompt_made_by": "test", "visual_review": None, "sidecar_sha1": "0" * 40, "video_sha1": "1" * 40}


def status(line, limit=cd.MAX_PENETRATION_MM):
    p, r, n = cd.validate_line(line, limit)
    return cd.status_of(p, r, line), p, r, n


def expect(line, want_status, *substrings, limit=cd.MAX_PENETRATION_MM):
    st, p, r, n = status(line, limit)
    text = " | ".join(p + r + n)
    assert st == want_status, f"status {st} != {want_status}: {text}"
    for s in substrings:
        assert s in text, f"'{s}' not in: {text}"


def test_good_line_passes():
    expect(good_line(), "pass")


def test_missing_or_empty_facts_fail():
    ln = good_line()
    del ln["facts"]
    expect(ln, "fail", "missing field facts")
    ln = good_line()
    ln["facts"] = None
    expect(ln, "fail", "facts missing (null)")
    ln = good_line()
    ln["facts"] = {}
    expect(ln, "fail", "facts is empty")
    ln = good_line()
    del ln["facts"]["objects"]["blue"]["grasp_s"]
    expect(ln, "fail", "grasp_s missing")


def test_placeholders_fail():
    for field, value, why in (("prompt", "TODO", "placeholder 'TODO'"), ("scene_text", "SCENE.", "placeholder 'SCENE'"),
                              ("action_text", "", "action_text is empty"),
                              ("action_text", "The robot arm moves the {object}.", "unfilled template")):
        ln = good_line()
        ln[field] = value
        if field != "prompt":
            ln["prompt"] = ln["scene_text"] + " " + ln["action_text"]
        expect(ln, "fail", why)


def test_prompt_must_equal_scene_plus_action():
    ln = good_line()
    ln["prompt"] = SCENE + "  " + ACTION
    expect(ln, "fail", "prompt != scene_text")
    ln["prompt"] = SCENE + " The robot arm lifts the red cube."
    expect(ln, "fail", "prompt != scene_text")


def test_claim_about_wrong_object_fails():
    ln = good_line()
    ln["claims"][1] = {"type": "lift", "object": "red", "target": None}  # red never rises
    expect(ln, "fail", "claim lift(red): rise_cm")
    ln = good_line()
    ln["claims"][0] = {"type": "grasp", "object": "red", "target": None}
    expect(ln, "fail", "claim grasp(red)")
    ln = good_line()
    ln["claims"][2] = {"type": "place_on", "object": "blue", "target": "table"}  # blue ends on red, not the table
    expect(ln, "fail", "target not in end_supports")
    ln = good_line()
    ln["claims"][2] = {"type": "place_on", "object": "red", "target": "blue"}  # red touches blue but is below it
    expect(ln, "fail", "end center z")
    ln = good_line()
    ln["claims"][0] = {"type": "grasp", "object": "green_cube", "target": None}
    expect(ln, "fail", "not a free object")
    ln = good_line()
    ln["claims"][0] = {"type": "moves", "object": "far", "target": None}
    expect(ln, "fail", "outside the image in every frame")
    ln = good_line()
    ln["claims"][0] = {"type": "grasp", "object": "blue", "target": None, "note": "x"}
    expect(ln, "fail", "exactly the keys")


def test_release_still_and_joint_claims():
    ln = good_line()
    ln["claims"] += [{"type": "release", "object": "blue", "target": None},
                     {"type": "still", "object": "red", "target": None}]
    expect(ln, "pass")
    f = synthetic_facts()
    f["objects"]["blue"]["end_supports"].append("gripper0_leftfinger")
    ln = good_line(f)
    ln["claims"].append({"type": "release", "object": "blue", "target": None})
    expect(ln, "fail", "gripper bodies touching at the end = ['gripper0_leftfinger']")
    ln = good_line()
    ln["action_text"] = "The robot arm pushes the open drawer until it is closed."
    ln["prompt"] = SCENE + " " + ln["action_text"]
    ln["claims"] = [{"type": "close", "object": "drawer_link", "target": "drawer_slide"}]
    st, p, r, n = status(ln)
    assert st == "needs_visual_review" and len(r) == 1 and "direction (close) is not checked" in r[0], r
    assert any("'open drawer'" in x for x in n), "the adjective 'open' must be noted, not flagged"
    ln["visual_review"] = {"result": "pass", "reviewer": "test", "note": "drawer moves inward and shuts"}
    expect(ln, "pass")
    ln["visual_review"]["result"] = "fail"
    expect(ln, "fail", "visual review failed")
    ln["visual_review"] = None
    ln["claims"] = [{"type": "close", "object": "blue", "target": "drawer_slide"}]
    expect(ln, "fail", "object must be the joint")
    for c in ({"type": "close", "object": "drawer_link", "target": None},          # body only
              {"type": "close", "object": "drawer_slide", "target": None},         # joint only
              {"type": "close", "object": "drawer_link", "target": "drawer_link"}):  # body as target
        ln["claims"] = [c]
        expect(ln, "needs_visual_review", "joint drawer_slide change = -0.1000 m")
    ln["claims"] = [{"type": "press", "object": "door_link", "target": None}]
    expect(ln, "fail", "|change| = 0.")


def test_on_and_still_joint_claims():
    ln = good_line()
    ln["claims"].append({"type": "on", "object": "blue", "target": "table"})  # blue rests on the table at the start
    expect(ln, "pass", "start center z")
    ln["claims"][-1] = {"type": "on", "object": "blue", "target": "red"}
    expect(ln, "fail", "target not in start_supports")
    ln["claims"][-1] = {"type": "still", "object": "door_link", "target": None}
    expect(ln, "pass", "joint door_hinge max - min")
    ln["claims"][-1] = {"type": "still", "object": "door_link", "target": "door_hinge"}
    expect(ln, "pass")
    ln["claims"][-1] = {"type": "still", "object": "drawer_link", "target": None}
    expect(ln, "fail", "joint drawer_slide max - min = 0.1000")
    ln["claims"][-1] = {"type": "still", "object": "red", "target": None}
    expect(ln, "pass", "moved_cm = 0.0")


def test_verb_scan():
    found, notes = cd.scan_verbs("The arm is lifting the cube, lifted it, let go, and lets go; it pours water.")
    assert [l for l, _ in found] == ["lift", "lift", "let go", "let go", "pour"], found
    found, notes = cd.scan_verbs("It opens the open drawer, moves close to the closed lid and closes it.")
    assert [l for l, _ in found] == ["open", "move", "close"], found
    assert len(notes) == 3
    ln = good_line()
    ln["action_text"] = ACTION[:-1] + " and pours water."
    ln["prompt"] = SCENE + " " + ln["action_text"]
    expect(ln, "needs_visual_review", "verb 'pours' has no automatic check")
    ln["action_text"] = "The robot arm is lifting and releasing the blue cube."
    ln["prompt"] = SCENE + " " + ln["action_text"]
    ln["claims"] = [{"type": "lift", "object": "blue", "target": None}]
    expect(ln, "needs_visual_review", "verb 'releasing' is not covered")


def test_no_state_needs_visual_review():
    ln = good_line()
    ln.update(evidence_type="no_state", facts=None, claims=[], sidecar_sha1=None)
    expect(ln, "needs_visual_review", "no_state")
    ln["visual_review"] = {"result": "pass", "reviewer": "test", "note": "watched the full clip"}
    expect(ln, "pass")
    ln["facts"] = synthetic_facts()
    expect(ln, "fail", "no_state entries must have facts: null")


def test_penetration_depth_rule():
    f = synthetic_facts()
    f["penetrations"] = [[5, "blue", "red", -4.2, "blue", "red"]]  # counted at 3 mm, but within 10 mm
    f["penetration_frames"] = [5]
    f["min_contact_dist_mm"] = -4.2
    expect(good_line(f), "pass", "penetration within 10.0 mm: 1 frames deeper than 3.0 mm")
    f["penetrations"].append([6, "blue", "table", -12.0, "blue", None])
    f["penetration_frames"] = [5, 6]
    expect(good_line(f), "fail", "penetration deeper than 10.0 mm", "-12.0 mm between blue and table")
    expect(good_line(f), "pass", limit=20.0)
    f["penetrations"] = [[7, "far", "world", -500.0, "far", None]]  # parked object never in view: ignored
    f["penetration_frames"] = []
    expect(good_line(f), "pass", "ignored 1 penetrating pairs")
    f["penetration_frames"] = [7]  # inconsistent with the per-pair list
    expect(good_line(f), "fail", "does not match")


ALOHA_FINGERS = ((("vx300s_left/left_finger_link",), ("vx300s_left/right_finger_link",)),
                 (("vx300s_right/left_finger_link",), ("vx300s_right/right_finger_link",)))


def test_grasp_needs_both_fingers():
    g = simclip.FINGER_GROUPS
    assert simclip.is_grasp({"gripper0_leftfinger", "gripper0_finger_joint2_tip"}, g)
    assert simclip.is_grasp({"gripper0_finger_joint1_tip", "gripper0_rightfinger", "robot0_right_hand"}, g)
    assert not simclip.is_grasp({"gripper0_leftfinger", "gripper0_finger_joint1_tip"}, g)  # pad + tip, one finger
    assert not simclip.is_grasp({"robot0_right_hand", "gripper0_rightfinger"}, g)
    assert simclip.is_grasp({"gripper0_leftfinger", "gripper0_finger_joint1_tip"}, None)  # rule without fingers
    assert simclip.is_grasp({"vx300s_right/left_finger_link", "vx300s_right/right_finger_link"}, ALOHA_FINGERS)
    assert not simclip.is_grasp({"vx300s_left/left_finger_link", "vx300s_right/right_finger_link"}, ALOHA_FINGERS)
    tr = synthetic_track()
    tr["touch"]["blue"] = [{"gripper0_leftfinger", "gripper0_finger_joint1_tip"}] * 121
    o = simclip.compute_facts(tr, DT, 0.0)["objects"]["blue"]
    assert o["touch_s"] and o["grasp_s"] == []
    m = mujoco.MjModel.from_xml_string(TWO_SPHERES.format(x=0.13, grip="gripper0_finger"))
    idx = simclip.scene_index(m)
    try:
        simclip.check_finger_groups(idx["names"], idx["grip"], g)
        raise AssertionError("finger groups that match no gripper body were accepted")
    except ValueError as e:
        assert "matches no gripper body" in str(e)


def test_schema_types():
    ln = good_line()
    ln["clip_start_s"] = "0.0"
    expect(ln, "fail", "field clip_start_s has the wrong type")
    ln = good_line()
    ln["split"] = "training"
    expect(ln, "fail", "split = 'training'")
    ln = good_line()
    ln["schema_version"] = 1
    expect(ln, "fail", "schema_version = 1")
    ln = good_line()
    ln["facts"]["objects"]["blue"]["moved_cm"] = float("nan")
    expect(ln, "fail", "moved_cm missing or not a finite number")


# ----------------------------------------------------------------------------------------------- across entries
def entry(i, episode, split, camera="threequarter", vid=None, cid=None):
    ln = good_line()
    ln.update(id=cid or f"clip{i}", video=vid or f"clips/clip{i}.mp4", episode_key=episode, split=split,
              camera=camera)
    return {"where": f"m.jsonl:{i}", "line": ln, "problems": [], "video_real": None}


def test_episode_in_two_splits_fails():
    es = [entry(1, "ep/a", "train"), entry(2, "ep/a", "val", camera="agentview"), entry(3, "ep/b", "train")]
    conflicts = cd.cross_entry_problems(es)
    assert conflicts == {"ep/a": ["train", "val"]}
    assert all("several splits" in " ".join(e["problems"]) for e in es[:2]) and not es[2]["problems"]


def test_duplicates_fail_all_involved():
    es = [entry(1, "ep/a", "train"), entry(2, "ep/b", "train", cid="clip1"),
          entry(3, "ep/c", "train", vid="clips/clip1.mp4"), entry(4, "ep/d", "train")]
    cd.cross_entry_problems(es)
    assert "duplicate id" in " ".join(es[0]["problems"]) and "duplicate id" in " ".join(es[1]["problems"])
    assert "duplicate video" in " ".join(es[2]["problems"]) and "duplicate video" in " ".join(es[0]["problems"])
    assert not es[3]["problems"]


def test_quota_keeps_episodes_together():
    es = [entry(1, "ep/a", "train"), entry(2, "ep/a", "train", camera="agentview"), entry(3, "ep/b", "train"),
          entry(4, "ep/c", "train"), entry(5, "ep/c", "train", camera="agentview")]
    pick = lambda n: [e["line"]["id"] for e in (cd.select_quota(es, n) or [])] or None  # noqa: E731
    assert pick(2) == ["clip2", "clip1"]  # both cameras of ep/a (sorted by camera name)
    assert pick(3) == ["clip2", "clip1", "clip3"]
    assert pick(4) is None  # ep/c has 2 clips and cannot be split
    assert pick(5) == ["clip2", "clip1", "clip3", "clip5", "clip4"]
    assert pick(1) == ["clip3"]  # ep/a (2) does not fit, ep/b (1) does


# ----------------------------------------------------------------------------------------------- paths and format
def test_path_containment():
    tmp = tempfile.mkdtemp()
    try:
        root, extra = os.path.join(tmp, "train"), os.path.join(tmp, "train_extra")
        os.makedirs(root)
        os.makedirs(extra)
        open(os.path.join(extra, "x.mp4"), "w").close()
        os.symlink(os.path.join(extra, "x.mp4"), os.path.join(root, "link.mp4"))
        r = os.path.realpath(root)
        for rel in ("../train_extra/x.mp4", os.path.join(extra, "x.mp4"), "./a.mp4", "a//b.mp4"):
            assert cd.resolve_inside(r, rel)[1] is not None, rel
        assert "outside the dataset root" in cd.resolve_inside(r, "link.mp4")[1]
        assert cd.resolve_inside(r, "clips/a.mp4")[1] is None
    finally:
        shutil.rmtree(tmp)


def make_video(path, rate="24", frames=121, size="832x480"):
    subprocess.run([cd.ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate={rate}", "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-crf", "18", path], check=True)


def test_video_format_exact():
    tmp = tempfile.mkdtemp()
    try:
        good, slow, short, trunc = (os.path.join(tmp, n) for n in ("good.mp4", "slow.mp4", "short.mp4", "trunc.mp4"))
        make_video(good)
        props, p = cd.probe_video(good)
        assert p == [] and props["fps"] == "24/1" and props["frames_decoded"] == 121, (props, p)
        make_video(slow, rate="23999/1000")  # prints "24 fps" in the banner; v1 accepted it (audit M1)
        props, p = cd.probe_video(slow)
        assert any("fps 23999/1000" in x for x in p), (props, p)
        make_video(short, frames=120)
        assert any("decoded 120 frames" in x for x in cd.probe_video(short)[1])
        with open(good, "rb") as fh:
            data = fh.read()
        with open(trunc, "wb") as fh:
            fh.write(data[:len(data) // 2])
        props, p = cd.probe_video(trunc)
        assert p and ("exit" in p[0]), (props, p)
    finally:
        shutil.rmtree(tmp)


# ----------------------------------------------------------------------------------------------- state validation (H4)
TOY = """<mujoco><worldbody>
  <light pos="0 0 3"/>
  <geom name="floor" type="plane" size="1 1 0.1" rgba="0.6 0.6 0.6 1"/>
  <body name="ball" pos="0 0 0.05"><freejoint/><geom type="sphere" size="0.05" rgba="0.2 0.4 0.9 1"/></body>
  <body name="gripper0_pad" mocap="true" pos="0.5 0 0.05"><geom type="sphere" size="0.05" rgba="0.9 0.3 0.2 1"/></body>
</worldbody></mujoco>"""


def toy_states(n=40, hz=20.0, irregular=False):
    m = mujoco.MjModel.from_xml_string(TOY)
    t = np.arange(n) / hz
    if irregular:
        t = t + 0.3 * np.sin(np.arange(n)) / hz  # steps vary by up to about 60 %
        t[0] = 0.0
    qpos = np.tile(m.qpos0, (n, 1))
    qpos[:, 0] = np.linspace(0.0, 0.2, n)  # the ball rolls 20 cm in +x
    states = np.concatenate([t[:, None], qpos, np.zeros((n, m.nv))], axis=1)
    mp = np.zeros((n, 1, 3))
    mp[:, 0, 0] = np.linspace(0.5, 0.2995, n)  # the pad ends 0.5 mm inside the ball (margin 0: no contact if apart)
    mp[:, 0, 2] = 0.05
    mq = np.tile([1.0, 0, 0, 0], (n, 1, 1))
    return m, states, mp, mq


def test_state_validation():
    m, st, mp, mq = toy_states()
    for bad, why in ((st[:, :-1], "1 + nq + nv"), (np.concatenate([st, st[:, :1]], 1), "1 + nq + nv")):
        try:
            simclip.validate_states(m, bad, 20.0, mocap_pos=mp, mocap_quat=mq)
            raise AssertionError("width error not raised")
        except ValueError as e:
            assert why in str(e)
    try:
        simclip.validate_states(m, st, 20.0)
        raise AssertionError("mocap error not raised")
    except ValueError as e:
        assert "mocap" in str(e)
    _, st_irr, _, _ = toy_states(irregular=True)
    try:
        simclip.validate_states(m, st_irr, 20.0, mocap_pos=mp, mocap_quat=mq)
        raise AssertionError("irregular time error not raised")
    except ValueError as e:
        assert "allow_irregular_time" in str(e)
    _, times, _, checks = simclip.validate_states(m, st_irr, 20.0, allow_irregular_time=True, mocap_pos=mp,
                                                  mocap_quat=mq)
    assert times is not None and checks["time"].startswith("irregular")
    _, times, _, checks = simclip.validate_states(m, st, 20.0, mocap_pos=mp, mocap_quat=mq)
    assert times is None and checks["time"].startswith("uniform")
    try:
        simclip.clip_window(40, 20.0, end_s=-1.0)
        raise AssertionError("negative end_s accepted")
    except ValueError:
        pass


def test_lookat_camera_edge_cases():
    xml = simclip.add_lookat_camera("<mujoco><worldbody/></mujoco>", "top", (0, 0, 2), (0, 0, 0))
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert np.allclose(d.cam_xmat[0].reshape(3, 3)[:, 2], [0, 0, 1], atol=1e-6)  # looks along -z (down)
    try:
        simclip.add_lookat_camera(xml, "bad", (0, 0, 1), (0, 0, 1))
        raise AssertionError("coincident eye/target accepted")
    except ValueError:
        pass


def test_toy_render_end_to_end():
    """Irregular clock + mocap restore + render + manifest_line_v2 + checker, on a toy scene (about 5 s)."""
    m, st, mp, mq = toy_states(irregular=True)
    tmp = tempfile.mkdtemp()
    try:
        out = os.path.join(tmp, "clips")
        cams = {"front": dict(eye=(0.3, -1.2, 0.4), target=(0.2, 0.0, 0.05), fovy=45.0)}
        try:  # the ball rolls during the whole episode: no settled state to pad with
            simclip.render_clip(TOY, st, 20.0, "front", out, "toy_0", cameras=cams, hide_groups=(),
                                allow_irregular_time=True, mocap_pos=mp, mocap_quat=mq, finger_groups=None)
            raise AssertionError("padding with an unsettled state was accepted")
        except ValueError as e:
            assert "no recorded state where all in-view objects rest" in str(e), e
        s = simclip.render_clip(TOY, st, 20.0, "front", out, "toy_0", cameras=cams, hide_groups=(),
                                allow_irregular_time=True, mocap_pos=mp, mocap_quat=mq, finger_groups=None,
                                settle_start=False)
        assert sorted(os.listdir(out)) == ["toy_0.json", "toy_0.mp4", "toy_0_first.png", "toy_0_sheet.png"]
        with open(s["json"]) as fh:
            meta = json.load(fh)
        assert meta["state_checks"]["time"].startswith("irregular") and meta["schema_version"] == 2
        ball = meta["facts"]["objects"]["ball"]
        assert ball["end_supports"] == ["floor", "gripper0_pad"] or ball["end_supports"] == ["gripper0_pad", "world"], \
            ball["end_supports"]  # the pad reaches the ball only if the mocap pose was restored
        assert ball["touch_s"] and abs(ball["moved_cm"] - 20.0) < 0.5
        line = simclip.manifest_line_v2(tmp, "clips/toy_0.mp4", "toy", "roll", "toy/roll/demo_0", "train", "front",
                                        "A blue ball lies on a gray floor.", "A red pad touches the ball.",
                                        [{"type": "touch", "object": "ball", "target": None}], "test")
        with open(os.path.join(tmp, "manifest_toy.jsonl"), "w") as fh:
            fh.write(json.dumps(line) + "\n")
        report, code = cd.run_check(tmp, [os.path.join(tmp, "manifest_toy.jsonl")])
        e = report["entries"][0]
        assert code == 0 and e["status"] == "pass", e
        assert report["exported"] == {"train": 1, "val": 0, "test": 0}
        # a stale sidecar (facts edited after the manifest was written) must fail
        meta["facts"]["objects"]["ball"]["moved_cm"] = 99.0
        with open(s["json"], "w") as fh:
            json.dump(meta, fh)
        e = cd.run_check(tmp, [os.path.join(tmp, "manifest_toy.jsonl")])[0]["entries"][0]
        assert e["status"] == "fail" and any("sidecar_sha1" in r for r in e["reasons"]) and \
            any("facts differ" in r for r in e["reasons"]), e["reasons"]
    finally:
        shutil.rmtree(tmp)


HOVER = """<mujoco><worldbody>
  <light pos="0 0 3"/>
  <geom name="floor" type="plane" size="1 1 0.1" rgba="0.6 0.6 0.6 1"/>
  <body name="ball" pos="0 0 0.06"><freejoint/><geom type="sphere" size="0.05" rgba="0.2 0.4 0.9 1"/></body>
  <body name="robot0_link1" pos="0.4 0 0.3"><joint name="robot0_joint1" type="hinge" axis="0 0 1"/>
    <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.02" contype="0" conaffinity="0"/></body>
</worldbody></mujoco>"""


def hover_states(robot_speed, n=40, hz=20.0):
    """Ball hovers 1 cm above the floor in state 0, 5 mm in state 1, rests from state 2 on; then rolls slowly."""
    m = mujoco.MjModel.from_xml_string(HOVER)
    qpos = np.tile(m.qpos0, (n, 1))
    qpos[:, 2] = [0.06, 0.055] + [0.05] * (n - 2)
    qpos[10:, 0] = np.linspace(0.0, 0.1, n - 10)  # rolls 10 cm from state 10 on
    qpos[:, 7] = robot_speed * np.arange(n) / hz
    t = np.arange(n) / hz
    return np.concatenate([t[:, None], qpos, np.zeros((n, m.nv))], axis=1)


def test_settled_start():
    tmp = tempfile.mkdtemp()
    try:
        cams = {"front": dict(eye=(0.3, -1.0, 0.4), target=(0.05, 0.0, 0.05), fovy=45.0)}
        kw = dict(cameras=cams, hide_groups=(), finger_groups=None)
        s = simclip.render_clip(HOVER, hover_states(0.0), 20.0, "front", tmp, "hover", **kw)
        with open(s["json"]) as fh:
            meta = json.load(fh)
        f = meta["facts"]
        assert f["settle_skip_s"] == 0.1 and meta["episode"]["settle"]["padding_state"] == 2
        assert abs(f["pad_start_s"] - (5.0 - 1.95 + 0.1)) < 1e-9, f["pad_start_s"]
        assert meta["frames"]["source_index"][0] == 2.0, "padding holds state 2, not the hovering state 0"
        assert f["objects"]["ball"]["start_supports"] == ["world"], "the ball rests on the floor at frame 0"
        assert abs(f["objects"]["ball"]["moved_cm"] - 10.0) < 0.01
        try:  # padding needed while the robot joint turns at 0.5 rad/s at the settled state
            simclip.render_clip(HOVER, hover_states(0.5), 20.0, "front", tmp, "hover_moving", **kw)
            raise AssertionError("padding with a moving arm was accepted")
        except ValueError as e:
            assert "padding would freeze a moving arm" in str(e) and "robot0_joint1" in str(e), e
        s = simclip.render_clip(HOVER, hover_states(0.5), 20.0, "front", tmp, "hover_v1", settle_start=False, **kw)
        with open(s["json"]) as fh:
            meta = json.load(fh)
        assert meta["frames"]["source_index"][0] == 0.0 and meta["facts"]["objects"]["ball"]["start_supports"] == []
    finally:
        shutil.rmtree(tmp)


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
