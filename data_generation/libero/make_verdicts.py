"""Verdicts for review_v3.py --write, from the visual review of review_v3/review_00..48.png (frames 0, 69, 103, 120
of every planned clip, viewed by the libero agent on 2026-11-19). All viewed variants matched their action text;
the STUDY_SCENE4 in_held wording was changed after viewing ('lowers it under' -> 'puts it under'; same clips)."""
import json
import os

HOME = os.path.expanduser("~")
plan = json.load(open(os.path.join(HOME, "sim_video/data/libero/review_v3/plan.json")))["plan"]
BASE = ("viewed frames 0, 69, 103 and 120 (contact-sheet cells, not the full video) of each listed clip, both "
        "cameras; scene text (white arm, table/desk/floor, room, fixed furniture, fixed camera) matches; ")
WHAT = {
    "place_on": "the object is carried and set down on the named target and released",
    "lower_onto": "the object is lifted and lowered onto the named target; the gripper is still at it at the end",
    "lower_onto_held": "the object is lowered onto the named target and the gripper still holds it at the end",
    "lower_onto_nograsp": "the bowl is lifted and lowered onto the plate",
    "in": "the object goes into the named container/drawer/compartment/shelf space",
    "in_held": "the object is put into the named container/drawer/shelf space and still held at the end",
    "close_complete": "the drawer is open at frame 0 and fully closed at the end (direction checked)",
    "closing": "the drawer is open at frame 0 and pushed in but not fully closed at the end",
    "open_complete": "the middle drawer is closed at frame 0 and pulled open at the end (direction checked)",
    "turn": "the gripper reaches the stove knob and turns it; no flame or light is visible",
}
v = {"variants": {}, "clips": {}}
for p in plan:
    var = p["key"].rsplit("|", 1)[1]
    pad = var.startswith("pad_")
    core = var[4:] if pad else var
    note = BASE + WHAT[core] + (". The arm is still at the start (padding), then acts" if pad else "")
    if "direction" in " ".join(p["unmeasured"]):
        note += ("; left/right/front/behind words match the image and the end positions in ID.json (object vs "
                 "reference y or x, all clips of the task)")
    if "study_scene4" in p["key"] and core == "in_held":
        note += "; wording changed after viewing to 'puts it under' (the book is pushed in sideways)"
    v["variants"][p["key"]] = {"verdict": "pass", "note": note + "."}
json.dump(v, open(os.path.join(HOME, "sim_video/data/libero/review_v3/verdicts.json"), "w"), indent=0)
print(len(v["variants"]), "variant verdicts")
