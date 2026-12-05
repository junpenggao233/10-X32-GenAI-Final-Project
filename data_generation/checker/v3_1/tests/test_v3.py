"""Tests of check_dataset v3.1: every failure case of the second audit (reviews/astra_review_2_v2_samples.md), the three
C02 edits, a check run on the 16 sample clips, and (v3.1) test_joint_limit_tolerance_v3_1 for the close/open tolerance
min(5 % of the range, 1 cm slide, 0.05 rad hinge). Standard library only (the checker uses numpy if present).

Run:  TMPDIR=<scratch folder> python tests/test_v3.py [--sample DIR] [-k NAME]
      (cd ~/sim_video/data/simclip_v3_1 && TMPDIR=$PWD/tmp nice -n 10 ~/sim_video/.venv/bin/python
       tests/test_v3.py --sample ~/sim_video/data/simclip_v3/sample_v2)
The sample folder is only read; files that tests modify are copies in a temporary folder that is removed.
Environment: SIMCLIP_SAMPLE (sample folder), SIMCLIP_FFMPEG (ffmpeg for format checks), SIMCLIP_FFMPEGS (extra
ffmpeg builds for the banner test, separated by ':').
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import check_dataset as cd  # noqa: E402
import sample_v3 as sv  # noqa: E402

SAMPLE = os.environ.get("SIMCLIP_SAMPLE", sv.DEFAULT_SAMPLE)
FFMPEG = os.environ.get("SIMCLIP_FFMPEG") or None
_CACHE = {}


# ----------------------------------------------------------------------------------------------- helpers
def lines(reworded=False):
    if reworded not in _CACHE:
        _CACHE[reworded] = sv.sample_lines(SAMPLE, reworded)
    return copy.deepcopy(_CACHE[reworded])


def clip(prefix, reworded=False):
    hits = [l for l in lines(reworded) if l["id"].startswith(prefix)]
    assert len(hits) == 1, (prefix, [l["id"] for l in hits])
    return hits[0]


def meta_of(line):
    return sv.load_meta(SAMPLE, line)


def check(line, meta=None):
    return cd.check_line(line, meta if meta is not None else meta_of(line))


def entry(line, meta=None, where="test"):
    return cd.fill_entry(cd.new_entry(where, line), check(line, meta))


def with_action(line, action, claims=None):
    l = copy.deepcopy(line)
    l["action_text"] = action
    l["prompt"] = l["scene_text"] + " " + action
    if claims is not None:
        l["claims"] = claims
    return l


def claim_result(line, claim, meta=None):
    meta = meta if meta is not None else meta_of(line)
    return cd.eval_claim(claim, line["facts"], cd.Evidence(meta, line["facts"]))


def joined(r):
    return " | ".join(r["problems"])


def statuses(entries):
    return [cd.final_status(e) for e in entries]


def tmpdir():
    return tempfile.mkdtemp(prefix="simclip_v3_test_")


def copy_clip(line, root):
    src = os.path.join(SAMPLE, line["video"][:-4])
    dst = os.path.join(root, line["video"][:-4])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for suf in (".mp4", ".json", "_first.png"):
        shutil.copyfile(src + suf, dst + suf)


def write_jsonl(path, rows):
    with open(path, "w") as fh:
        for r in rows:
            fh.write((r if isinstance(r, str) else json.dumps(r)) + "\n")


def clone(line, k, cam):
    l = copy.deepcopy(line)
    l["id"] = f"{line['id']}_copy{k}_{cam}"
    l["camera"] = cam
    l["video"] = f"x/{l['id']}.mp4"
    l["episode_key"] = f"test/episode_{k}"
    l["video_sha1"] = hashlib.sha1(l["id"].encode()).hexdigest()
    return l


def template_record(ids, tid, var, fam="all", verdict="pass"):
    return {"scope": "template", "template_id": tid, "template_variant": var, "camera_family": fam,
            "reviewed_clip_ids": ids, "reviewer": "test-fixture", "verdict": verdict,
            "note": "test fixture, not a real review", "date": "2026-11-19"}


def review(entries, recs):
    for where, r in recs:
        assert cd.review_record_problem(r) is None, cd.review_record_problem(r)
    cd.resolve_reviews(entries, recs)
    return statuses(entries)


# ----------------------------------------------------------------------------------------------- H1: text scan
def items_of(text):
    return [(d["item"], d["form"]) for d in cd.scan_prompt(text)]


def test_opened_is_a_verb_and_adjective_needs_a_determiner():
    assert ("open", "opened") in items_of("The robot opened drawers.")  # audit: v2 read it as an adjective
    assert [i for i, _ in items_of("It pushes the open drawer.") if i in ("open", "open_state")] == ["open_state"]
    assert "close" in [i for i, _ in items_of("It pushes the drawer closed.")]
    d = [x for x in cd.scan_prompt("It pushes the drawer almost closed.") if x["item"] == "close"]
    assert d and d[0]["covered_by"] == ["closing"], d
    assert [i for i, _ in items_of("The cup stands close to the plate.") if i in ("close", "direction")] == ["direction"]


def test_open_gripper_handover_actor_and_robot_motion_are_found():
    c13 = clip("aloha_insertion_scripted_000")
    found = {d["item"] for d in cd.scan_prompt(c13["prompt"])}
    assert {"open_state", "robot_motion", "actor"} <= found  # audit: 'open gripper' skipped, gripper state unreviewed
    # 'lowers its open gripper' is a robot motion: the insert claim must NOT cover it as the verb 'lower'
    assert "lower" not in found
    c11 = clip("aloha_transfer_cube_scripted_000")
    found = {d["item"] for d in cd.scan_prompt(c11["prompt"])}
    assert {"handover", "actor", "direction", "robot_motion"} <= found  # audit: 'hands ... over' was not scanned


def test_full_prompt_is_scanned():
    c10 = clip("libero_goal_put_the_bowl")
    scene_items = {d["item"] for d in cd.scan_prompt(c10["scene_text"])}
    assert {"appearance", "camera_view", "direction"} <= scene_items


def test_unlisted_relations_fail():
    for prefix, item in (("libero_90_living_room", "direction"), ("libero_90_study", "direction"),
                         ("aloha_transfer_cube_scripted_000", "handover"), ("aloha_transfer_cube_scripted_001", "actor"),
                         ("aloha_insertion_scripted_000", "open_state")):
        l = clip(prefix, reworded=True)
        l["unmeasured"] = [u for u in l["unmeasured"] if u != item]
        r = check(l)
        assert f"'{item}'" in joined(r) and "neither covered" in joined(r), (prefix, joined(r))
        l = clip(prefix, reworded=True)  # listed -> no hard problem, but a review is needed
        r = check(l)
        assert not r["problems"] and any("unmeasured items" in x for x in r["review_needs"]), (prefix, r["problems"])
    l = clip("libero_goal_put_the_bowl")
    l["unmeasured"] = l["unmeasured"] + ["nonsense"]
    assert "unknown unmeasured items" in joined(check(l))


def test_start_states_are_not_events_after_then():
    # real coffee_preparation prompts: "... then pushes the lid, which swings down and rests on the pod"; 'rests' must
    # not be timed by a start-state claim (on) of another object (v3 first version: 32 false order failures)
    l = clip("libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_31")  # drawer moves from 0.667 s
    claims = l["claims"] + [C("on", "akita_black_bowl_1_main", "table")]
    l2 = with_action(l, "The robot arm closes the top drawer of the cabinet, then the bowl rests on the table.", claims)
    r = check(l2)
    assert not [p for p in r["problems"] if p.startswith("order")] and "order" in r["uncovered_items"], r["problems"]


def test_verb_not_covered_by_claim_type_fails():
    l = clip("mimicgen_stack_d1_demo_23", reworded=True)  # claims grasp, lift, lower_onto
    l2 = with_action(l, "The robot arm grasps the small red cube, lifts it, and places it on the larger green cube.")
    assert "'place'" in joined(check(l2)), joined(check(l2))  # 'places' needs place_on (completed), not lower_onto


# ----------------------------------------------------------------------------------------------- H1: the C02 edits
EDIT_GREEN = "The robot arm grasps the larger green cube, lifts it, and places it on the red cube."
EDIT_ORDER = "The robot arm places the red cube on the green cube, then lifts it."
EDIT_INSERT = "The robot arm inserts the red cube into the green cube."


def c02_edits(base):
    ins = {"type": "insert", "object": "cubeA_main", "target": "cubeB_main"}
    return {"green": with_action(base, EDIT_GREEN), "order": with_action(base, EDIT_ORDER),
            "insert": with_action(base, EDIT_INSERT, base["claims"] + [ins])}


def test_c02_audit_edits_never_pass_with_a_clip_review():
    base = clip("mimicgen_stack_d1_demo_23")  # as written (claims grasp, lift, place_on)
    rec = ("reviews.jsonl:1", cd.clip_review(base, "test-fixture", "pass", "fixture for the original prompt"))
    for name, l in c02_edits(base).items():
        e = entry(l)
        st = review([e], [rec])[0]
        assert st != "pass", name
        assert any("stale" in n for n in e["review_notes"]), (name, e["review_notes"])
    e = entry(c02_edits(base)["order"])
    assert any(p.startswith("order:") for p in e["problems"]), e["problems"]  # hard failure from event times
    # the original C02 text with its own clip review still fails: contact with the green cube only in the last 2 frames
    e = entry(base)
    assert review([e], [rec]) == ["fail"] and "2 of the last 7 frames" in " ".join(e["problems"])


def test_c02_edits_never_pass_with_a_template_review():
    base = clip("mimicgen_stack_d1_demo_23", reworded=True)  # 'lowers it onto', template mimicgen/stack lower_onto
    meta = meta_of(base)
    good = [entry(clone(base, k, cam), meta) for k in range(3) for cam in ("threequarter", "agentview")]
    ids = [e["line"]["id"] for e in good[:5]]
    rec = ("reviews.jsonl:1", template_record(ids, base["template_id"], base["template_variant"]))
    swap = with_action(base, "The robot arm grasps the larger green cube, lifts it, and lowers it onto the small red cube.")
    order = with_action(base, "The robot arm lowers the red cube onto the green cube, then lifts it.")
    ins = with_action(base, EDIT_INSERT, base["claims"] + [{"type": "insert", "object": "cubeA_main",
                                                              "target": "cubeB_main"}])
    for l in (swap, order, ins):
        l["unmeasured"] = check(l, meta)["uncovered_items"]
    edits = [entry(clone(l, 10 + k, "threequarter"), meta) for k, l in enumerate((swap, order, ins))]
    st = review(good + edits, [rec])
    assert st[:6] == ["pass"] * 6, st  # the sixth clip was not among the reviewed ones but has a reviewed prompt
    assert st[6:] == ["needs_review", "fail", "needs_review"], st
    assert "not the prompt of a reviewed clip" in " ".join(edits[0]["review_notes"])
    assert any(p.startswith("order:") for p in edits[1]["problems"])
    assert "claims, unmeasured items or variant_conditions differ" in " ".join(edits[2]["review_notes"])


# ----------------------------------------------------------------------------------------------- reviews
def test_clip_review_is_bound_to_prompt_and_video():
    l = clip("mimicgen_stack_d1_demo_23", reworded=True)
    ok = cd.clip_review(l, "test-fixture", "pass", "fixture")
    assert review([entry(l)], [("r:1", ok)]) == ["pass"]
    stale_video = dict(ok, video_sha1="0" * 40)
    assert review([entry(l)], [("r:1", stale_video)]) == ["needs_review"]
    stale_prompt = dict(ok, prompt_sha1=cd.prompt_sha1(l["prompt"] + " "))
    assert review([entry(l)], [("r:1", stale_prompt)]) == ["needs_review"]
    e = entry(l)
    assert review([e], [("r:1", dict(ok, verdict="fail"))]) == ["fail"]
    assert review([entry(l)], []) == ["needs_review"]


def test_template_review_rules():
    base = clip("mimicgen_stack_d1_demo_23", reworded=True)
    meta = meta_of(base)
    tid, var = base["template_id"], base["template_variant"]
    mk = lambda: [entry(clone(base, k, cam), meta) for k in range(3) for cam in ("threequarter", "agentview")]  # noqa
    es = mk()
    only_tq = [e["line"]["id"] for e in es if e["line"]["camera"] == "threequarter"]
    assert len(only_tq) == 3
    assert cd.review_record_problem(template_record(only_tq, tid, var)) is not None  # < 5 clips
    tq = [entry(clone(base, k, "threequarter"), meta) for k in range(10, 15)]
    es = mk() + tq
    st = review(es, [("r:1", template_record([e["line"]["id"] for e in tq], tid, var))])
    assert all(s == "needs_review" for s in st), st  # 'all' but no reviewed agentview clip
    es = mk() + [entry(clone(base, k, "threequarter"), meta) for k in range(10, 15)]
    st = review(es, [("r:1", template_record([e["line"]["id"] for e in es[6:]], tid, var, fam="threequarter"))])
    assert [s for e, s in zip(es, st) if e["line"]["camera"] == "agentview"] == ["needs_review"] * 3
    assert [s for e, s in zip(es, st) if e["line"]["camera"] == "threequarter"] == ["pass"] * 8
    # a clip whose facts break the variant conditions is not covered (C01 facts: 0.75 s padding, condition <= 0.5)
    c01 = clip("mimicgen_stack_d0_demo_727", reworded=True)
    odd = clone(with_action(base, base["action_text"]), 20, "threequarter")
    odd["facts"] = c01["facts"]
    es = mk()
    e_odd = entry(odd, meta_of(c01))
    assert e_odd["conditions_ok"] is False and not e_odd["problems"]
    st = review(es + [e_odd], [("r:1", template_record([e["line"]["id"] for e in es[:5]], tid, var))])
    assert st[:6] == ["pass"] * 6 and st[6] == "needs_review", st
    # a reviewed clip with a hard problem invalidates the review; verdict fail fails every covered clip
    es = mk()
    es[0]["problems"].append("synthetic hard problem")
    st = review(es, [("r:1", template_record([e["line"]["id"] for e in es[:5]], tid, var))])
    assert st == ["fail"] + ["needs_review"] * 5, st
    es = mk()
    st = review(es, [("r:1", template_record([e["line"]["id"] for e in es[:5]], tid, var, verdict="fail"))])
    assert st == ["fail"] * 6, st


def test_no_state_and_template_warnings_need_clip_reviews():
    c15 = clip("aloha_transfer_cube_human_000")
    c16 = clip("aloha_transfer_cube_human_001")
    es = [entry(clone(c15, k, "top"), meta_of(c15)) for k in range(5)]
    st = review(es, [("r:1", template_record([e["line"]["id"] for e in es], c15["template_id"],
                                             c15["template_variant"]))])
    assert st == ["needs_review"] * 5, st
    e = entry(c16)
    assert review([e], [("r:1", cd.clip_review(c16, "test-fixture", "pass", "fixture"))]) == ["pass"]
    base = clip("libero_goal_put_the_bowl")
    warn = dict(base, template_expected=False, template_notes=["bowl not on the stove"])
    e = entry(warn)
    assert any("CLIP review" in x for x in e["review_needs"])
    mb = meta_of(base)
    es = [entry(clone(base, k, "threequarter"), mb) for k in range(5)] + [entry(clone(warn, 9, "threequarter"), mb)]
    st = review(es, [("r:1", template_record([x["line"]["id"] for x in es[:5]], base["template_id"],
                                             base["template_variant"], fam="threequarter"))])
    assert st == ["pass"] * 5 + ["needs_review"], st


# ----------------------------------------------------------------------------------------------- H2: endpoint claims
def C(t, o, tg=None, **kw):
    return sv.C(t, o, tg, **kw)


def test_place_on_needs_a_released_resting_object():
    cases = {"mimicgen_stack_d0_demo_727": ("cubeA_main", "cubeB_main", "gripper body still touches"),
             "mimicgen_stack_d1_demo_23": ("cubeA_main", "cubeB_main", "2 of the last 7 frames"),
             "libero_90_living_room": ("chocolate_pudding_1_main", "living_room_table_col", "gripper body still"),
             "libero_90_study": ("porcelain_mug_1_main", "study_table", "gripper body still touches")}
    for prefix, (o, t, why) in cases.items():
        l = clip(prefix)
        r = claim_result(l, C("place_on", o, t))
        assert not r["ok"] and why in r["msg"], (prefix, r["msg"])
        assert claim_result(l, C("lower_onto", o, t))["ok"], prefix
    l = clip("libero_goal_put_the_bowl")
    assert claim_result(l, C("place_on", "akita_black_bowl_1_main", "flat_stove_1_burner"))["ok"]
    # the C01 speed rule alone: 20.9 cm/s at the end
    l = clip("mimicgen_stack_d0_demo_727")
    f = copy.deepcopy(l["facts"])
    f["objects"]["cubeA_main"]["end_supports"] = ["cubeB_main"]
    r = cd.eval_claim(C("place_on", "cubeA_main", "cubeB_main"), f, cd.Evidence(meta_of(l), f))
    assert not r["ok"] and "end speed 20.86" in r["msg"], r["msg"]


def test_held_release_and_start_claims():
    l = clip("libero_90_living_room")
    assert claim_result(l, C("held_at_end", "chocolate_pudding_1_main"))["ok"]
    l = clip("mimicgen_stack_d1_demo_23")
    assert not claim_result(l, C("held_at_end", "cubeA_main"))["ok"]
    assert not claim_result(l, C("release", "cubeA_main"))["ok"]  # gripper touches until 4.875 s (window 4.75 s)
    for prefix, o in (("mimicgen_coffee", "coffee_pod_main"), ("mimicgen_hammer", "hammer_root")):
        r = claim_result(clip(prefix), C("release", o))
        assert r["ok"] and r["review"], prefix
        assert claim_result(clip(prefix), C("held_at_start", o))["ok"]
    assert not claim_result(clip("mimicgen_stack_d0_demo_727"), C("release", "cubeA_main"))["ok"]
    assert claim_result(clip("mimicgen_stack_d0_demo_727"), C("still_at_start", "robot"))["ok"]  # 0.75 s
    assert not claim_result(clip("mimicgen_stack_d1_demo_23"), C("still_at_start", "robot"))["ok"]


def test_close_complete_closing_and_review():
    l = clip("mimicgen_hammer")
    dr, j = "CabinetObject_drawer_link", "CabinetObject_goal_slidey"
    # C04: 9.8 mm from the stop and still moving at 0.12 m/s in the last frame: reaching the stop counts (lead decision)
    r = claim_result(l, C("close", dr, j, limit="hi"))
    assert r["ok"] and r["review"] and "last-frame speed 0.1158" in r["msg"], r["msg"]
    assert not claim_result(l, C("closing", dr, j, limit="hi"))["ok"]  # complete, so not 'almost closed'
    assert not claim_result(l, C("close", dr, j, limit="lo"))["ok"]  # wrong limit
    # in progress: the same clip cut 0.5 s earlier (drawer 6 cm from the stop) -> closing, not close
    meta = copy.deepcopy(meta_of(l))
    f = copy.deepcopy(l["facts"])
    v = meta["articulation_values"][j]
    meta["articulation_values"][j] = v[:12] * 0 + [v[0]] * 12 + v[:-12]
    ev = cd.Evidence(meta, f)
    assert abs(ev.art[j][-1] - v[-13]) < 1e-12 and v[-13] < -0.05, v[-13]
    assert not cd.eval_claim(C("close", dr, j, limit="hi"), f, ev)["ok"]
    assert cd.eval_claim(C("closing", dr, j, limit="hi"), f, ev)["ok"]
    assert not cd.eval_claim(C("closing", dr, j, limit="lo"), f, ev)["ok"]  # wrong direction
    for prefix in ("libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_18",
                   "libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_31"):
        l = clip(prefix)
        args = ("white_cabinet_1_cabinet_top", "white_cabinet_1_top_level")
        assert claim_result(l, C("close", *args, limit="hi"))["ok"]
        assert not claim_result(l, C("closing", *args, limit="hi"))["ok"]  # complete, so not 'almost closed'
        assert not claim_result(l, C("open", *args, limit="lo"))["ok"]
    # C03: the lid reaches its stop (0.028 rad) 0.125 s before the end -> close holds
    l = clip("mimicgen_coffee")
    assert claim_result(l, C("close", "coffee_machine_lid_main", "coffee_machine_lid_main_joint0", limit="lo"))["ok"]


def _shifted(line, j, end):
    """(facts, Evidence) of `line` with every value of joint j shifted so that the last frame is `end`."""
    meta = copy.deepcopy(meta_of(line))
    f = copy.deepcopy(line["facts"])
    v0 = meta["articulation_values"][j]
    v = [x + end - v0[-1] for x in v0]
    meta["articulation_values"][j] = v
    f["articulations"][j].update(start=v[0], end=v[-1], change=v[-1] - v[0], min=min(v), max=max(v))
    return f, cd.Evidence(meta, f)


def test_joint_limit_tolerance_v3_1():
    # v3.1: tol = min(5 % of the range, 0.01 m slide, 0.05 rad hinge)
    assert abs(cd.joint_limit_tol([-1.0, 0.0], "slide") - 0.01) < 1e-12  # MimicGen drawer: was 0.05 m in v3
    assert abs(cd.joint_limit_tol([-0.16, 0.01], "slide") - 0.0085) < 1e-12  # LIBERO drawer: 5 % is smaller, unchanged
    assert abs(cd.joint_limit_tol([0.0, 2.0944], "hinge") - 0.05) < 1e-12  # coffee lid: was 0.1047 rad in v3
    assert abs(cd.joint_limit_tol([0.0, 0.5], "hinge") - 0.025) < 1e-12  # small hinge range: 5 % is smaller
    # MimicGen drawer (C04, range [-1, 0] m, closed = hi): the real clip ends 9.8 mm from the stop -> still complete
    l = clip("mimicgen_hammer")
    dr, j = "CabinetObject_drawer_link", "CabinetObject_goal_slidey"
    r = claim_result(l, C("close", dr, j, limit="hi"))
    assert r["ok"] and "(tol 0.0100)" in r["msg"], r["msg"]
    # the same motion ending 3 cm from the stop: complete under v3 (3 cm <= 5 cm), not under v3.1 -> closing
    f, ev = _shifted(l, j, -0.03)
    assert abs(ev.art[j][-1] + 0.03) < 1e-9 and abs(ev.art[j][-1]) <= 0.05  # within the old v3 tolerance
    assert not cd.eval_claim(C("close", dr, j, limit="hi"), f, ev)["ok"]
    assert cd.eval_claim(C("closing", dr, j, limit="hi"), f, ev)["ok"]
    # 8 mm from the stop: complete (inside 1 cm), so not 'closing'
    f, ev = _shifted(l, j, -0.008)
    assert cd.eval_claim(C("close", dr, j, limit="hi"), f, ev)["ok"]
    assert not cd.eval_claim(C("closing", dr, j, limit="hi"), f, ev)["ok"]
    # coffee lid (C03, hinge, range [0, 2.0944] rad, closed = lo): ends at 0.028 rad -> complete
    l = clip("mimicgen_coffee")
    lid, j = "coffee_machine_lid_main", "coffee_machine_lid_main_joint0"
    r = claim_result(l, C("close", lid, j, limit="lo"))
    assert r["ok"] and "(tol 0.0500)" in r["msg"], r["msg"]
    # ending at 0.08 rad: complete under v3 (<= 0.1047 rad), not under v3.1 -> closing
    f, ev = _shifted(l, j, 0.08)
    assert not cd.eval_claim(C("close", lid, j, limit="lo"), f, ev)["ok"]
    assert cd.eval_claim(C("closing", lid, j, limit="lo"), f, ev)["ok"]
    # LIBERO drawer stops at +0.0017 m against the limit 0.01 m: 8.3 mm <= 8.5 mm (5 % of 0.17 m) -> still complete
    l = clip("libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_31")
    r = claim_result(l, C("close", "white_cabinet_1_cabinet_top", "white_cabinet_1_top_level", limit="hi"))
    assert r["ok"] and "(tol 0.0085)" in r["msg"], r["msg"]


def test_open_then_close_in_one_clip():
    l = clip("libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_31")
    meta = copy.deepcopy(meta_of(l))
    f = copy.deepcopy(l["facts"])
    j = "white_cabinet_1_top_level"
    shut = 0.0017  # where the LIBERO drawers stop when closed (range upper limit 0.01; 5 % of the range = 0.0085)
    v = [shut] * 20 + [shut - 0.15 * min(1, k / 20) for k in range(40)] + \
        [shut - 0.15 * max(0, 1 - k / 20) for k in range(40)] + [shut] * 21
    meta["articulation_values"][j] = v
    a = f["articulations"][j]
    a.update(start=shut, end=shut, change=0.0, min=min(v), max=shut)
    ev = cd.Evidence(meta, f)
    args = ("white_cabinet_1_cabinet_top", j)
    assert cd.eval_claim(C("close", *args, limit="hi"), f, ev)["ok"]  # was away from the limit, ends there at rest
    assert not cd.eval_claim(C("open", *args, limit="lo"), f, ev)["ok"]
    assert not cd.eval_claim(C("closing", *args, limit="hi"), f, ev)["ok"]  # net change 0


def test_insertion_and_support_need_review():
    r = claim_result(clip("aloha_insertion_scripted_000"), C("insert", "peg", "socket"))
    assert r["ok"] and r["review"]
    r = claim_result(clip("mimicgen_stack_d1_demo_23"), C("insert", "cubeA_main", "cubeB_main"))
    assert r["ok"] and r["review"], r  # stack-as-insert: contact holds, so only a review can reject it
    r = claim_result(clip("libero_goal_put_the_bowl"), C("on", "akita_black_bowl_1_main", "table"))
    assert r["ok"] and "normals" in r["review"]


# ----------------------------------------------------------------------------------------------- M6: evidence and facts
def test_sidecar_must_hold_per_frame_evidence():
    l = clip("mimicgen_stack_d1_demo_23", reworded=True)
    for k in ("contacts", "objects", "frames", "settings"):
        m = meta_of(l)
        del m[k]
        assert "ID.json" in joined(check(l, m)), k
    m = meta_of(l)
    m["objects"]["cubeA_main"]["center_world"] = m["objects"]["cubeA_main"]["center_world"][:120]
    assert "center_world" in joined(check(l, m))
    m = meta_of(l)
    m["settings"]["finger_groups"] = None
    assert "finger_groups" in joined(check(l, m))
    m = meta_of(l)
    m["settings"]["finger_groups"] = [[["gripper0_"], ["gripper0_rightfinger"]]]
    assert "overlap" in joined(check(l, m))


def test_facts_recomputed_from_evidence():
    l = clip("mimicgen_stack_d1_demo_23", reworded=True)
    m = meta_of(l)
    assert not check(l, m)["problems"]
    l2 = copy.deepcopy(l)
    l2["facts"]["objects"]["cubeA_main"]["grasp_s"] = [[2.0, 4.875]]
    assert "grasp_s" in joined(check(l2, m))
    l2 = copy.deepcopy(l)
    l2["facts"]["objects"]["cubeA_main"]["moved_cm"] += 0.5
    assert "moved_cm" in joined(check(l2, m))
    m2 = meta_of(l)
    m2["contacts"][-1] = [p for p in m2["contacts"][-1] if "cubeA_main" not in p[:2]]
    assert "supports disagree with the per-frame contacts" in joined(check(l, m2)), joined(check(l, m2))


def test_policy_ranges_and_exact_fps():
    l = clip("libero_goal_put_the_bowl")
    l2 = copy.deepcopy(l)
    l2["facts"]["touch_tol_mm"] = 2.0
    assert "policy" in joined(check(l2))
    l2 = copy.deepcopy(l)
    l2["facts"]["objects"]["akita_black_bowl_1_main"]["in_view_frac"] = 1.5
    assert "in_view_frac outside" in joined(check(l2))
    m = meta_of(l)
    m["video"]["fps"] = 23.999
    assert "exactly 24" in " ".join(cd.sidecar_identity_problems(m, l))


# ----------------------------------------------------------------------------------------------- M3, M4, M5, M6: files
BANNER_6 = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'a.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:00:05.04, start: 0.000000, bitrate: 462 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 832x480, 458 kb/s, 24 fps, 24 tbr, 12288 tbn (default)
    Metadata:
      handler_name    : VideoHandler
Output #0, framemd5, to 'pipe:':
  Metadata:
    major_brand     : isom
  Stream #0:0(und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 832x480, q=2-31, 458 kb/s, 24 fps, 24 tbr, 12288 tbn (default)
Stream mapping:
  Stream #0:0 -> #0:0 (copy)
"""
BANNER_7 = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'a.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:00:05.04, start: 0.000000, bitrate: 462 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 832x480, 458 kb/s, 24 fps, 24 tbr, 12288 tbn (default)
      Metadata:
        handler_name    : VideoHandler
Stream mapping:
  Stream #0:0 -> #0:0 (copy)
Output #0, framemd5, to 'pipe:':
  Stream #0:0(und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 832x480, q=2-31, 458 kb/s, 24 fps, 24 tbr, 12288 tbn (default)
"""


def test_ffmpeg_banner_orders():
    for b in (BANNER_6, BANNER_7):  # FFmpeg 6.1.1: Output before Stream mapping; 7.0.2 / 9.0.2: after
        container, streams = cd.parse_banner(b)
        assert container == "mov,mp4,m4a,3gp,3g2,mj2" and [s[0] for s in streams] == ["Video"], streams
    two = BANNER_7.replace("Stream mapping:", "  Stream #0:1[0x2](und): Audio: aac, 48000 Hz\nStream mapping:", 1)
    two = BANNER_6.replace("Output #0", "  Stream #0:1[0x2](und): Audio: aac, 48000 Hz\nOutput #0", 1)
    assert [s[0] for s in cd.parse_banner(two)[1]] == ["Video", "Audio"]


def ffmpeg_builds():
    paths = [p for p in os.environ.get("SIMCLIP_FFMPEGS", "").split(":") if p]
    paths += ["/usr/bin/ffmpeg", os.path.expanduser(
        "~/.local/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")]
    try:
        paths.append(cd.ffmpeg_exe(FFMPEG))
    except RuntimeError:
        pass
    seen, out = set(), []
    for p in paths:
        if os.path.isfile(p) and os.path.realpath(p) not in seen:
            seen.add(os.path.realpath(p))
            out.append(p)
    return out


def test_probe_with_every_available_ffmpeg_build():
    video = os.path.join(SAMPLE, clip("mimicgen_stack_d1_demo_23")["video"])
    builds = ffmpeg_builds()
    assert builds, "no ffmpeg found"
    for exe in builds:
        props, probs = cd.probe_video(video, exe)
        assert not probs and props["streams"] == ["Video"] and props["frames_decoded"] == 121, (exe, probs, props)
        print(f"    probe ok with {cd.ffmpeg_version(exe)}")


def test_png_must_equal_decoded_frame0():
    a, b = clip("libero_goal_put_the_bowl"), clip("mimicgen_stack_d1_demo_23")
    va = os.path.join(SAMPLE, a["video"])
    probs, info = cd.png_problems(va, va[:-4] + "_first.png", FFMPEG)
    assert not probs and info["png_mean_abs_diff"] == 0.0, (probs, info)
    probs, _ = cd.png_problems(va, os.path.join(SAMPLE, b["video"][:-4] + "_first.png"), FFMPEG)
    assert probs and "differs" in probs[0]
    probs, _ = cd.png_problems(va, va[:-4] + "_sheet.png", FFMPEG)
    assert probs and "RGB bytes" in probs[0]


def test_malformed_entries_never_abort_the_run():
    root = tmpdir()
    try:
        good = clip("libero_goal_put_the_bowl")
        copy_clip(good, root)
        bad_types = dict(good, id="x2", episode_key=[], video_sha1=7)
        rows = ["{not json", "null", "42", "[]", {"episode_key": [], "id": ["a"]}, bad_types, good]
        man = os.path.join(root, "manifest_test.jsonl")
        write_jsonl(man, rows)
        report, code = cd.run_check(root, [man], [], check_format=False)
        st = [e["status"] for e in report["entries"]]
        assert st == ["fail"] * 6 + ["needs_review"], st
        assert code == 1 and os.path.isfile(os.path.join(root, "check_report.json"))
    finally:
        shutil.rmtree(root)


def test_duplicate_video_content_across_splits_fails():
    a = clip("libero_goal_put_the_bowl")
    b = dict(copy.deepcopy(a), id="other", video="other/other.mp4", episode_key="other/ep", split="val")
    es = [cd.new_entry("m:1", a), cd.new_entry("m:2", b)]
    cd.cross_entry_problems(es)
    assert all("duplicate video content" in " ".join(e["problems"]) for e in es)


def test_manifests_are_explicit():
    root = tmpdir()
    try:
        try:
            cd.main(["--root", root, "--check-only"])
            raise AssertionError("--manifests must be required")
        except SystemExit as ex:
            assert ex.code == 2
        good = clip("libero_goal_put_the_bowl")
        copy_clip(good, root)
        write_jsonl(os.path.join(root, "manifest_a.jsonl"), [good])
        write_jsonl(os.path.join(root, "manifest_a.jsonl.bak"), ["{broken backup"])
        report, _ = cd.run_check(root, [os.path.join(root, "manifest_a.jsonl")], [], check_format=False)
        assert [e["where"] for e in report["entries"]] == ["manifest_a.jsonl:1"]
    finally:
        shutil.rmtree(root)


# ----------------------------------------------------------------------------------------------- M5: allocation
def fake_entries(spec):
    """spec: [(source, task, episode_key, [cameras])] -> passing train entries."""
    out = []
    for src, task, ep, cams in spec:
        for c in cams:
            l = {"source": src, "task": task, "episode_key": ep, "camera": c, "split": "train", "id": f"{ep}_{c}",
                 "clip_start_s": 0.0, "video": f"{ep}_{c}.mp4", "prompt": "p"}
            out.append({"line": l, "status": "pass", "schema_ok": True})
    return out


def test_feasible_quota_that_greedy_missed():
    es = fake_entries([("s", "t", "ep/a", ["c1", "c2"]), ("s", "t", "ep/b", ["c1"]), ("s", "t", "ep/c", ["c1", "c2"])])
    sel, rep = cd.allocate(es, {"sources": {"s": 4}})
    assert sel is not None and len(sel) == 4 and {e["line"]["episode_key"] for e in sel} == {"ep/a", "ep/c"}, rep
    sel, rep = cd.allocate(es, {"sources": {"s": 4}, "cameras": {"s": {"c1": 2, "c2": 2}}})
    assert sel is not None and len(sel) == 4
    sel, rep = cd.allocate(es, {"sources": {"s": 4}, "cameras": {"s": {"c1": 3, "c2": 1}}})
    assert sel is None and rep["errors"], rep  # whole episodes cannot give 3 + 1


def test_task_and_camera_counts_and_infeasible():
    spec = [("m", f"task{t}", f"m/t{t}/ep{k}", ["a", "b"] if k % 3 else ["a"]) for t in range(3) for k in range(10)]
    es = fake_entries(spec)
    alloc = {"sources": {"m": 30}, "tasks": {"m": {"task0": 10, "task1": 10, "task2": 10}},
             "cameras": {"m": {"a": 18, "b": 12}}}
    sel, rep = cd.allocate(es, alloc)
    assert sel is not None, rep
    by = lambda k: {v: sum(1 for e in sel if e["line"][k] == v) for v in {e["line"][k] for e in sel}}  # noqa
    assert by("task") == {"task0": 10, "task1": 10, "task2": 10} and by("camera") == {"a": 18, "b": 12}
    eps = {}
    for e in sel:
        eps.setdefault(e["line"]["episode_key"], set()).add(e["line"]["camera"])
    full = {e["line"]["episode_key"]: {x["line"]["camera"] for x in es if x["line"]["episode_key"] ==
                                       e["line"]["episode_key"]} for e in sel}
    assert eps == full  # whole episodes only
    bad = dict(alloc, cameras={"m": {"a": 10, "b": 20}})
    assert cd.allocate(es, bad)[0] is None
    assert cd.allocate(es, {"sources": {"m": 30, "other": 0}})[0] is not None
    assert cd.allocate(es, {"sources": {"x": 0}})[0] is None  # source m has passing clips but no entry


def test_target_4000_allocation_is_exact_and_fast():
    spec = []
    for k in range(525):
        spec.append(("mimicgen_stack", "stack", f"mg/stack/{k}", ["agentview", "threequarter"] if k % 17 else
                     ["threequarter"]))
    for t in range(9):
        for k in range(42):
            spec.append(("mimicgen_other", f"task{t}", f"mg/{t}/{k}", ["agentview", "threequarter"]))
    for t in range(90):
        for k in range(12):
            spec.append(("libero", f"lib{t}", f"lib/{t}/{k}", ["agentview", "threequarter"] if (k + t) % 23 else
                         ["agentview"]))
    for t in ("transfer_cube", "insertion"):
        for k in range(63):
            spec.append(("aloha_scripted", t, f"al/{t}/{k}", ["angle", "top"]))
    for k in range(42):
        spec.append(("aloha_human", "transfer_cube", f"alh/{k}", ["top"]))
    es = fake_entries(spec)
    alloc = {"sources": {"mimicgen_stack": 1000, "mimicgen_other": 720, "libero": 2000, "aloha_scripted": 240,
                         "aloha_human": 40}, "total": 4000}
    t0 = time.time()
    sel, rep = cd.allocate(es, alloc)
    t1 = time.time() - t0
    assert sel is not None and len(sel) == 4000, rep
    alloc2 = dict(alloc, tasks={"mimicgen_other": {f"task{t}": 80 for t in range(9)}},
                  cameras={"libero": {"agentview": 1000, "threequarter": 1000}})
    t0 = time.time()
    sel2, rep2 = cd.allocate(es, alloc2)
    t2 = time.time() - t0
    assert sel2 is not None and len(sel2) == 4000, rep2
    assert sum(1 for e in sel2 if e["line"]["source"] == "libero" and e["line"]["camera"] == "agentview") == 1000
    print(f"    4000-clip allocation: {t1:.2f} s (source counts), {t2:.2f} s (+ task and camera counts)")


# ----------------------------------------------------------------------------------------------- M5: export revision
def test_export_revision_and_stale_csv_removal():
    root = tmpdir()
    try:
        picks = [clip("libero_goal_put_the_bowl"), clip("mimicgen_stack_d1_demo_23", reworded=True),
                 clip("libero_90_living_room", reworded=True)]
        for l in picks:
            copy_clip(l, root)
        man = os.path.join(root, "manifest_test.jsonl")
        write_jsonl(man, picks)
        write_jsonl(os.path.join(root, "reviews.jsonl"),
                    [cd.clip_review(l, "test-fixture", "pass", "test fixture, not a real review") for l in picks])
        for name in ("metadata_train.csv", "metadata_val.csv", "dataset_revision.json"):
            with open(os.path.join(root, name), "w") as fh:
                fh.write("stale\n")
        bad = {"sources": {"libero": 3, "mimicgen_stack": 1}}
        report, code = cd.run_check(root, [man], None, bad, None, ffmpeg=FFMPEG)
        assert code == 1 and report["export"]["errors"], report["export"]
        left = sorted(n for n in os.listdir(root) if n.startswith(("metadata_", "dataset_revision")))
        assert left == [], left  # stale files removed, nothing new written
        alloc_path = os.path.join(root, "alloc.json")
        with open(alloc_path, "w") as fh:
            json.dump({"sources": {"libero": 2, "mimicgen_stack": 1}, "total": 3}, fh)
        with open(alloc_path) as fh:
            alloc = json.load(fh)
        report, code = cd.run_check(root, [man], None, alloc, alloc_path, ffmpeg=FFMPEG)
        assert code == 0, (report["export"], [e["problems"] for e in report["entries"]])
        with open(os.path.join(root, "dataset_revision.json")) as fh:
            rev = json.load(fh)
        for name, h in rev["csv_sha256"].items():
            assert cd.sha256_file(os.path.join(root, name)) == h
        assert rev["check_report_sha256"] == cd.sha256_file(os.path.join(root, "check_report.json"))
        assert rev["counts"]["train"]["by_source"] == {"libero": 2, "mimicgen_stack": 1}
        assert rev["checker"] == cd.CHECKER_VERSION and rev["manifests_sha256"] and rev["reviews_sha256"]
        with open(os.path.join(root, "metadata_train.csv")) as fh:
            assert len(fh.read().strip().splitlines()) == 4
        argv = ["--root", root, "--manifests", "manifest_test.jsonl", "--allocation", alloc_path, "--out",
                os.path.join(root, "out")] + (["--ffmpeg", FFMPEG] if FFMPEG else [])
        assert cd.main(argv) == 0 and os.path.isfile(os.path.join(root, "out", "dataset_revision.json"))
        write_jsonl(os.path.join(root, "reviews.jsonl"), ['{"scope": "clip"}'])
        report, code = cd.run_check(root, [man], None, alloc, alloc_path, ffmpeg=FFMPEG)
        assert code == 1 and not os.path.exists(os.path.join(root, "metadata_train.csv"))
    finally:
        shutil.rmtree(root)


def test_make_line_for_pipelines():
    root = tmpdir()
    try:
        src = clip("libero_90_living_room", reworded=True)
        copy_clip(src, root)
        fields = {k: v for k, v in src.items() if k not in ("schema_version", "facts", "clip_start_s", "prompt",
                                                             "sidecar_sha1", "video_sha1")}
        fields["unmeasured"] = []
        line, r = cd.make_line(root, fields)
        assert "neither covered" in joined(r) and r["uncovered_items"] == src["unmeasured"], r["uncovered_items"]
        fields["unmeasured"] = r["uncovered_items"] + ["direction: the pudding ends to the right of the plate"]
        line, r = cd.make_line(root, fields)
        assert not r["problems"] and line == dict(src, unmeasured=fields["unmeasured"]), r["problems"]
    finally:
        shutil.rmtree(root)


# ----------------------------------------------------------------------------------------------- the 16 sample clips
EXPECT = {False: {"C01", "C02", "C08", "C09"}, True: set()}


def test_sample_16_clips():
    out = tmpdir()
    try:
        paths = sv.write_manifests(SAMPLE, out)
        for name, rew in (("as_written", False), ("reworded", True)):
            report, code = cd.run_check(SAMPLE, [paths[name]], [], out_dir=out, ffmpeg=FFMPEG)
            print(f"    {name}: {report['summary']}")
            fails = set()
            for k, e in enumerate(report["entries"], 1):
                tag = f"C{k:02d}"
                assert not [p for p in e["problems"] if "differs from decoded frame 0" in p or "streams" in p], e
                if e["status"] == "fail":
                    fails.add(tag)
                    print(f"      {tag} fail: {e['problems'][0][:150]}")
                else:
                    assert e["status"] == "needs_review", (tag, e)
            assert fails == EXPECT[rew], fails
            assert code == 1  # nothing passes without review records
    finally:
        shutil.rmtree(out)


# ----------------------------------------------------------------------------------------------- runner
def main():
    args = sys.argv[1:]
    global SAMPLE
    if "--sample" in args:
        SAMPLE = os.path.abspath(os.path.expanduser(args[args.index("--sample") + 1]))
    pick = args[args.index("-k") + 1] if "-k" in args else None
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    if pick:
        tests = [(n, f) for n, f in tests if pick in n]
    failed = []
    for n, f in tests:
        t0 = time.time()
        try:
            f()
            print(f"PASS {n} ({time.time() - t0:.1f} s)")
        except Exception:
            failed.append(n)
            print(f"FAIL {n}")
            traceback.print_exc()
    print(f"{len(tests) - len(failed)}/{len(tests)} passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
