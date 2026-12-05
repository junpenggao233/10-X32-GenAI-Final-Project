"""Schema-3 manifest lines for the 16 audit sample clips (reviews/sample_v2), built in memory from the v2 sample manifest.
The sample files are only read. Two versions:
    as_written  the v2 prompts unchanged, v3 claims for what they state (endpoint claims where they say "places",
                "closes", "holding")
    reworded    the endpoint wording of PIPELINE_GUIDE_v3.md where the v3 rules reject the v2 wording (C01, C02, C08,
                C09); C03 and C04 ("closes", "pushes the drawer closed") reach the joint stop and keep their wording
`unmeasured` is filled the way a pipeline does it: from check_line's uncovered_items of a first pass.
Usage: python sample_v3.py SAMPLE_DIR OUT_DIR  -> OUT_DIR/manifest_as_written.jsonl, OUT_DIR/manifest_reworded.jsonl
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import check_dataset as cd  # noqa: E402

DEFAULT_SAMPLE = os.path.expanduser("~/sim_video/data/simclip_v3/sample_v2")     # data, kept outside the code folder


def C(t, o, tg=None, **kw):
    c = {"type": t, "object": o, "target": tg}
    c.update(kw)
    return c


def F(path, op, value):
    return {"type": "fact", "path": path, "op": op, "value": value}


def E(t, o, tg=None, expect=True, **kw):
    c = C(t, o, tg, **kw)
    c["expect"] = expect
    return c


A, B = "cubeA_main", "cubeB_main"
POD, HOLDER, MACHINE = "coffee_pod_main", "coffee_machine_pod_holder_cup_base_main", "coffee_machine_root"
LID, LIDJ = "coffee_machine_lid_main", "coffee_machine_lid_main_joint0"
HAM, DRAWER, DRJ = "hammer_root", "CabinetObject_drawer_link", "CabinetObject_goal_slidey"
TOPD, TOPJ = "white_cabinet_1_cabinet_top", "white_cabinet_1_top_level"
PUD, LRT = "chocolate_pudding_1_main", "living_room_table_col"
MUG, DESK = "porcelain_mug_1_main", "study_table"
BOWL, BURNER = "akita_black_bowl_1_main", "flat_stove_1_burner"

# id prefix -> (template_id, variant, claims, conditions, reworded (variant, action_text, claims, conditions) or None)
SPEC = {
    "mimicgen_stack_d0_demo_727": (
        "mimicgen/stack", "still_first/place_on",
        [C("still_at_start", "robot"), C("grasp", A), C("lift", A), C("place_on", A, B)],
        [F("pad_start_s", ">", 0.5), E("moves", B, expect=False)],
        ("still_first/lower_onto", "The robot arm is still at first, then grasps the small red cube, lifts it, and "
                                   "lowers it onto the larger green cube.",
         [C("still_at_start", "robot"), C("grasp", A), C("lift", A), C("lower_onto", A, B)],
         [F("pad_start_s", ">", 0.5), E("place_on", A, B, expect=False), E("moves", B, expect=False)])),
    "mimicgen_stack_d1_demo_23": (
        "mimicgen/stack", "place_on",
        [C("grasp", A), C("lift", A), C("place_on", A, B)],
        [F("pad_start_s", "<=", 0.5), E("moves", B, expect=False)],
        ("lower_onto", "The robot arm grasps the small red cube, lifts it, and lowers it onto the larger green cube.",
         [C("grasp", A), C("lift", A), C("lower_onto", A, B)],
         [F("pad_start_s", "<=", 0.5), E("place_on", A, B, expect=False), E("moves", B, expect=False)])),
    "mimicgen_coffee_d0_demo_12": (
        "mimicgen/coffee", "held/insert/release/push_lid_closed",
        [C("held_at_start", POD), C("grasp", POD), C("insert", POD, HOLDER), C("release", POD), C("touch", MACHINE),
         C("close", LID, LIDJ, limit="lo")],
        [E("held_at_start", POD)], None),
    "mimicgen_hammer_cleanup_d0_demo_5": (
        "mimicgen/hammer_cleanup", "held/far/in/release/close",
        [C("held_at_start", HAM), C("moves", HAM), C("in", HAM, DRAWER), C("release", HAM),
         C("close", DRAWER, DRJ, limit="hi")],
        [E("held_at_start", HAM)], None),
    "mimicgen_threading_d0_demo_33": (
        "mimicgen/threading", "held/near",
        [C("held_at_start", "needle_obj_root"), C("moves", "needle_obj_root")],
        [E("held_at_end", "needle_obj_root"), E("moves", "tripod_obj_root", expect=False)], None),
    "libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_18": (
        "libero/libero_90/kitchen_scene5_close_the_top_drawer_of_the_cabinet", "still_first/close",
        [C("still_at_start", "robot"), C("close", TOPD, TOPJ, limit="hi")], [F("pad_start_s", ">", 0.5)], None),
    "libero_90_kitchen_scene5_close_the_top_drawer_of_the_cabinet_demo_31": (
        "libero/libero_90/kitchen_scene5_close_the_top_drawer_of_the_cabinet", "close",
        [C("close", TOPD, TOPJ, limit="hi")], [F("pad_start_s", "<=", 0.5)], None),
    "libero_90_living_room_scene6_put_the_chocolate_pudding_to_the_right_of_the_plate_demo_31": (
        "libero/libero_90/living_room_scene6_put_the_chocolate_pudding_to_the_right_of_the_plate", "place_on",
        [C("moves", PUD), C("place_on", PUD, LRT)], [F("pad_start_s", "<=", 0.5)],
        ("lower_onto/held_at_end", "The robot arm moves the chocolate pudding to the right of the plate and lowers it "
                                   "onto the table, still holding it.",
         [C("moves", PUD), C("lower_onto", PUD, LRT), C("held_at_end", PUD)],
         [F("pad_start_s", "<=", 0.5), E("place_on", PUD, LRT, expect=False)])),
    "libero_90_study_scene3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy_demo_9": (
        "libero/libero_90/study_scene3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy", "place_on",
        [C("moves", MUG), C("place_on", MUG, DESK), C("grasp", MUG), C("lift", MUG)], [F("pad_start_s", "<=", 0.5)],
        ("lower_onto", "The robot arm picks up the white mug and lowers it onto the desk to the right of the caddy.",
         [C("moves", MUG), C("lower_onto", MUG, DESK), C("grasp", MUG), C("lift", MUG)],
         [F("pad_start_s", "<=", 0.5), E("place_on", MUG, DESK, expect=False)])),
    "libero_goal_put_the_bowl_on_the_stove_demo_8": (
        "libero/libero_goal/put_the_bowl_on_the_stove", "place_on",
        [C("moves", BOWL), C("place_on", BOWL, BURNER)], [F("pad_start_s", "<=", 0.5)], None),
    "aloha_transfer_cube_scripted": (
        "aloha/scripted/transfer_cube", "handover/held_at_end",
        [C("grasp", "box"), C("lift", "box"), C("moves", "box"), C("held_at_end", "box")],
        [E("held_at_end", "box")], None),
    "aloha_insertion_scripted": (
        "aloha/scripted/insertion", "insert",
        [C("grasp", "socket"), C("grasp", "peg"), C("lift", "socket"), C("lift", "peg"), C("moves", "socket"),
         C("moves", "peg"), C("insert", "peg", "socket")],
        [E("held_at_end", "peg"), E("held_at_end", "socket")], None),
    "aloha_transfer_cube_human": ("aloha/human/transfer_cube", "per_episode", [], [], None),
}


def spec_for(cid):
    for k, v in SPEC.items():
        if cid.startswith(k):
            return v
    raise KeyError(cid)


def load_meta(sample_dir, line):
    with open(os.path.join(sample_dir, line["video"][:-4] + ".json")) as fh:
        return json.load(fh)


def upgrade(v2line, sample_dir, reworded=False):
    """A schema-3 line for one v2 sample line (unmeasured filled from a first check_line pass)."""
    tid, var, claims, conds, rew = spec_for(v2line["id"])
    line = copy.deepcopy(v2line)
    for k in ("visual_review", "template_expected", "template_notes"):
        line.pop(k, None)
    if reworded and rew is not None:
        var, action, claims, conds = rew
        line["action_text"] = action
        line["prompt"] = line["scene_text"] + " " + action
    line.update(schema_version=cd.MANIFEST_SCHEMA, template_id=tid, template_variant=var, claims=claims,
                variant_conditions=conds, unmeasured=[])
    meta = load_meta(sample_dir, line)
    line["unmeasured"] = cd.check_line(line, meta)["uncovered_items"]
    return line


def sample_lines(sample_dir=DEFAULT_SAMPLE, reworded=False):
    with open(os.path.join(sample_dir, "manifest_sample.jsonl")) as fh:
        v2 = [json.loads(l) for l in fh if l.strip()]
    return [upgrade(l, sample_dir, reworded) for l in v2]


def write_manifests(sample_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, rew in (("as_written", False), ("reworded", True)):
        p = os.path.join(out_dir, f"manifest_{name}.jsonl")
        with open(p, "w") as fh:
            for l in sample_lines(sample_dir, rew):
                fh.write(json.dumps(l) + "\n")
        paths[name] = p
    return paths


if __name__ == "__main__":
    print(write_manifests(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SAMPLE,
                          sys.argv[2] if len(sys.argv) > 2 else "."))
