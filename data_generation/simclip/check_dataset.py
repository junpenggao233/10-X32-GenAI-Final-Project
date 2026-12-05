"""Check every clip of a dataset folder (manifest schema v2) and export per-split CSVs with only passing clips.

Version 2 (after the audit reviews/astra_review_1_plan_code.md). Needs only the Python standard library and the ffmpeg
binary bundled with imageio-ffmpeg (or --ffmpeg PATH); it does not import MuJoCo.

Input: ROOT/manifest*.jsonl (or the files given with --manifest), one JSON object per clip, built with
simclip.manifest_line_v2 (schema below). Every entry gets a status:
    pass                 all checks hold (needs_visual_review reasons are cleared by visual_review.result == "pass")
    needs_visual_review  no hard failure, but some text is not covered by measured facts, or a claim's direction
                         (open/close/press/turn) cannot be checked automatically, or evidence_type == "no_state";
                         not exported unless visual_review.result == "pass"
    fail                 at least one hard failure (reasons listed per entry); one bad entry never stops the run

Checks per entry:
    schema     schema_version 2, all fields present with the right types, no placeholders (TODO, SCENE., empty, ...),
               prompt == scene_text + " " + action_text exactly
    facts      complete fact schema for sim_state; facts == null for no_state
    claims     every claim {"type", "object", "target"} holds for the NAMED object's facts (rules in CLAIM_RULES_DOC)
    verbs      every action verb in action_text (all inflections) is covered by a claim type, else needs_visual_review
    physics    no contact deeper than --max_penetration_mm (default 10 mm), ignoring objects never in view (the
               3 mm values in facts.penetrations / penetration_frames are kept for reporting)
    files      video path relative and inside ROOT (realpath containment); ID_first.png and ID.json next to it;
               sha1 of video and ID.json equal the manifest; ID.json matches id, camera, frames, fps, size,
               clip_start_s and the facts (deep equality)
    format     exact, from ffmpeg (no ffprobe needed): mp4 container with one stream, h264, yuv420p, 832x480, square
               pixels, packet timestamps spaced exactly 1/24 s (rational), 121 frames decoded with exit code 0 and no
               decoder error output
Checks across entries: duplicate ids, duplicate videos (same real path) and duplicate (episode_key, camera,
clip_start_s) all FAIL every entry involved (no first-wins); an episode_key that appears in two splits fails every
entry of that episode.

Outputs in ROOT:
    metadata_train.csv, metadata_val.csv, metadata_test.csv   columns video,prompt; passing clips only, sorted by
                                                              (source, episode_key, camera, clip_start_s, id)
    check_report.json   settings, manifests read, per-entry status and reasons, summary by source and split, quota
--quota SOURCE=N selects exactly N passing TRAIN clips of that source: episodes in sorted episode_key order, all
passing clips of an episode (both cameras, all windows) taken together or not at all. If exactly N cannot be reached,
no CSV is written and the exit code is 1. Sources without a quota export all passing train clips.

Usage:
    python check_dataset.py --root ~/sim_video/data/train_v2 [--manifest manifest_mimicgen.jsonl ...]
                            [--quota mimicgen=1800 --quota libero=2100] [--max_penetration_mm 10]
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
from fractions import Fraction

SCHEMA_VERSION = 2
SPLITS = ("train", "val", "test")
EVIDENCE_TYPES = ("sim_state", "no_state")
FORMAT = {"codec": "h264", "pix_fmt": "yuv420p", "width": 832, "height": 480, "fps": Fraction(24, 1), "frames": 121}

# Claim thresholds (cm for object motion; rad for hinges, m for slides).
MOVE_CM = 2.0          # moves: moved_cm >= MOVE_CM
LIFT_CM = 2.0          # lift: rise_cm >= LIFT_CM (largest rise above an earlier low point in the clip)
STILL_CM = 1.0         # still: moved_cm < STILL_CM
JOINT_CHANGE_MIN = 0.01  # open/close/press/turn: |change| >= JOINT_CHANGE_MIN (rad or m)

CLAIM_TYPES = ("moves", "lift", "grasp", "release", "place_on", "on", "insert", "in", "touch", "open", "close",
               "press", "turn", "still")
JOINT_CLAIMS = ("open", "close", "press", "turn")
TARGET_REQUIRED = ("place_on", "on", "insert", "in")
CLAIM_RULES_DOC = """
Claim = {"type", "object", "target"}. Object claims name a free object (root body name in facts.objects):
moves     moved_cm >= 2                           lift      rise_cm >= 2
grasp     grasp_s not empty (>= 2 distinct gripper bodies touch it in one frame)
touch     touch_s not empty (any gripper body touches it)
release   grasp_s not empty and no gripper body in end_supports
place_on  target in end_supports and object end center z > target end center z (body origins)   [end relation]
on        target in start_supports and object start center z > target start center z            [start relation]
insert,in target in end_supports
still     moved_cm < 1 (target null)
The target of place_on/on/insert/in is any name in the supports: a body name (table, peg, lid, drawer link) or a
free-object root name. Objects whose center is never inside the image (in_view_frac == 0) cannot be claimed.
Joint claims name a non-robot hinge/slide by its joint name or by the body it moves (in target, or in object with
target null); object may be the joint, its body or its free-object root:
open, close, press, turn   |change| >= 0.01 rad or m; the direction is not checked -> needs_visual_review
still (joint)              max - min < 0.01 rad or m over the clip (e.g. a drawer that stays open)
"""

# Action verbs and the claim types that cover them (a verb is covered if the clip has a claim of one of these types;
# the verb scan does not parse which object the verb refers to). Empty set: never covered -> visual review.
VERBS = {
    "lift": (("lift", "lifts", "lifting", "lifted"), {"lift"}),
    "raise": (("raise", "raises", "raising", "raised"), {"lift"}),
    "pick": (("pick", "picks", "picking", "picked"), {"lift", "grasp"}),
    "grasp": (("grasp", "grasps", "grasping", "grasped"), {"grasp"}),
    "grab": (("grab", "grabs", "grabbing", "grabbed"), {"grasp"}),
    "grip": (("grip", "grips", "gripping", "gripped"), {"grasp"}),
    "hold": (("hold", "holds", "holding", "held"), {"grasp"}),
    "carry": (("carry", "carries", "carrying", "carried"), {"grasp"}),
    "place": (("place", "places", "placing", "placed"), {"place_on", "insert", "in"}),
    "put": (("put", "puts", "putting"), {"place_on", "insert", "in"}),
    "stack": (("stack", "stacks", "stacking", "stacked"), {"place_on"}),
    "insert": (("insert", "inserts", "inserting", "inserted"), {"insert", "in"}),
    "fit": (("fit", "fits", "fitting", "fitted"), {"insert", "in"}),
    "lower": (("lower", "lowers", "lowering", "lowered"), {"moves", "place_on", "insert", "in"}),
    "release": (("release", "releases", "releasing", "released"), {"release"}),
    "let go": (("let go", "lets go", "letting go"), {"release"}),
    "drop": (("drop", "drops", "dropping", "dropped"), {"release"}),
    "open": (("open", "opens", "opening", "opened"), {"open"}),
    "close": (("close", "closes", "closing", "closed"), {"close"}),
    "shut": (("shut", "shuts", "shutting"), {"close"}),
    "push": (("push", "pushes", "pushing", "pushed"), {"moves", "open", "close", "press"}),
    "pull": (("pull", "pulls", "pulling", "pulled"), {"moves", "open", "close"}),
    "press": (("press", "presses", "pressing", "pressed"), {"press"}),
    "turn": (("turn", "turns", "turning", "turned"), {"turn"}),
    "rotate": (("rotate", "rotates", "rotating", "rotated"), {"turn"}),
    "twist": (("twist", "twists", "twisting", "twisted"), {"turn"}),
    "move": (("move", "moves", "moving", "moved"), {"moves"}),
    "slide": (("slide", "slides", "sliding", "slid"), {"moves"}),
    "roll": (("roll", "rolls", "rolling", "rolled"), {"moves"}),
    "fall": (("fall", "falls", "falling", "fell", "fallen"), {"moves"}),
    "touch": (("touch", "touches", "touching", "touched"), {"touch", "grasp"}),
    "pour": (("pour", "pours", "pouring", "poured"), set()),
    "tilt": (("tilt", "tilts", "tilting", "tilted"), set()),
    "flip": (("flip", "flips", "flipping", "flipped"), set()),
    "tip": (("tip", "tips", "tipping", "tipped"), set()),
    "topple": (("topple", "topples", "toppling", "toppled"), set()),
    "knock": (("knock", "knocks", "knocking", "knocked"), set()),
    "throw": (("throw", "throws", "throwing", "threw", "thrown"), set()),
    "toss": (("toss", "tosses", "tossing", "tossed"), set()),
    "hang": (("hang", "hangs", "hanging", "hung"), set()),
    "wipe": (("wipe", "wipes", "wiping", "wiped"), set()),
    "fold": (("fold", "folds", "folding", "folded"), set()),
    "stir": (("stir", "stirs", "stirring", "stirred"), set()),
    "scoop": (("scoop", "scoops", "scooping", "scooped"), set()),
}
# "open", "opened", "closed" directly before a noun are adjectives ("the open drawer"); "close to" is not a verb.
ADJECTIVE_FORMS = ("open", "opened", "closed")
# Words that can follow a verb form directly; any other word after an ADJECTIVE_FORM is taken as (part of) a noun
# phrase, so the form is read as an adjective and only noted.
FUNCTION_WORDS = set("""the a an this that these those it its them they their his her him my our your
to toward towards into onto on in at by with from of off up down out over under through and or but then while
again fully slowly quickly gently halfway partly partially completely slightly wide all both each every one two three
some until so as back away is was are were be been""".split())

PLACEHOLDER_WORDS = re.compile(r"\b(TODO|TBD|FIXME|XXX|SCENE|ACTION|PROMPT|PLACEHOLDER)\b")
PLACEHOLDER_ANY_CASE = re.compile(r"\b(todo|tbd|fixme|lorem ipsum)\b", re.I)
TEMPLATE_LEFTOVER = re.compile(r"\{[^{}]*\}|<[^<>]*>")
SHA1 = re.compile(r"^[0-9a-f]{40}$")


# ----------------------------------------------------------------------------------------------- small helpers
def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_problems(name, text):
    """Hard problems of a text field: not a string, empty, outer whitespace, placeholders, template leftovers."""
    if not isinstance(text, str):
        return [f"{name} is not a string"]
    if not text.strip():
        return [f"{name} is empty"]
    out = []
    if text != text.strip():
        out.append(f"{name} has leading or trailing whitespace")
    m = PLACEHOLDER_WORDS.search(text) or PLACEHOLDER_ANY_CASE.search(text)
    if m:
        out.append(f"{name} contains the placeholder '{m.group(0)}'")
    m = TEMPLATE_LEFTOVER.search(text)
    if m:
        out.append(f"{name} contains the unfilled template field '{m.group(0)}'")
    return out


def intervals_ok(v, last):
    return isinstance(v, list) and all(
        isinstance(iv, list) and len(iv) == 2 and is_num(iv[0]) and is_num(iv[1]) and 0 <= iv[0] <= iv[1] <= last + 1e-6
        for iv in v)


def names_ok(v):
    return isinstance(v, list) and all(isinstance(s, str) and s for s in v)


def vec3_ok(v):
    return isinstance(v, list) and len(v) == 3 and all(is_num(x) for x in v)


# ----------------------------------------------------------------------------------------------- facts schema
OBJECT_NUMBERS = ("moved_cm", "lift_cm", "net_dz_cm", "speed_end_cm_s", "rise_cm", "in_view_frac")
OBJECT_INTERVALS = ("gripper_contact_s", "touch_s", "grasp_s")
OBJECT_NAMES = ("start_supports", "end_supports")
OBJECT_VECTORS = ("start_pos_m", "end_pos_m")
ART_NUMBERS = ("start", "end", "change", "min", "max")
TOP_NUMBERS = ("pad_start_s", "settle_skip_s", "last_frame_s", "touch_tol_mm", "penetration_tol_mm",
               "joint_speed_tol")
MAX_PENETRATION_MM = 10.0  # fail if a contact not involving a never-visible object is deeper than this


def facts_problems(f):
    """Hard problems of a sim_state facts dict (complete schema, finite values)."""
    if not isinstance(f, dict):
        return ["facts is not an object"]
    if not f:
        return ["facts is empty"]
    out = []
    for k in TOP_NUMBERS:
        if not is_num(f.get(k)):
            out.append(f"facts.{k} missing or not a finite number")
    last = f.get("last_frame_s") if is_num(f.get("last_frame_s")) else 1e9
    if not names_ok(f.get("gripper_bodies")):
        out.append("facts.gripper_bodies missing or not a list of names")
    objs = f.get("objects")
    if not isinstance(objs, dict):
        out.append("facts.objects missing or not an object")
        objs = {}
    for name, o in objs.items():
        if not isinstance(o, dict):
            out.append(f"facts.objects.{name} is not an object")
            continue
        for k in OBJECT_NUMBERS:
            if not is_num(o.get(k)):
                out.append(f"facts.objects.{name}.{k} missing or not a finite number")
        for k in OBJECT_INTERVALS:
            if not intervals_ok(o.get(k), last):
                out.append(f"facts.objects.{name}.{k} missing or not a list of [t0, t1] intervals")
        for k in OBJECT_NAMES:
            if not names_ok(o.get(k)):
                out.append(f"facts.objects.{name}.{k} missing or not a list of names")
        for k in OBJECT_VECTORS:
            if not vec3_ok(o.get(k)):
                out.append(f"facts.objects.{name}.{k} missing or not [x, y, z]")
    for k in ("start_object_contacts", "end_object_contacts"):
        v = f.get(k)
        if not (isinstance(v, list) and all(isinstance(p, list) and len(p) == 2 and names_ok(p) for p in v)):
            out.append(f"facts.{k} missing or not a list of name pairs")
    for k in ("start_support_pos_m", "end_support_pos_m"):
        sp = f.get(k)
        if not (isinstance(sp, dict) and all(vec3_ok(v) for v in sp.values())):
            out.append(f"facts.{k} missing or not {{name: [x, y, z]}}")
    pens = f.get("penetrations")
    if not (isinstance(pens, list) and all(
            isinstance(p, list) and len(p) == 6 and is_int(p[0]) and isinstance(p[1], str) and isinstance(p[2], str)
            and is_num(p[3]) and all(x is None or isinstance(x, str) for x in p[4:]) for p in pens)):
        out.append("facts.penetrations missing or not [[frame, body1, body2, dist_mm, object1, object2], ...]")
    arts = f.get("articulations")
    if not isinstance(arts, dict):
        out.append("facts.articulations missing or not an object")
        arts = {}
    for name, a in arts.items():
        if not isinstance(a, dict):
            out.append(f"facts.articulations.{name} is not an object")
            continue
        for k in ART_NUMBERS:
            if not is_num(a.get(k)):
                out.append(f"facts.articulations.{name}.{k} missing or not a finite number")
        if a.get("type") not in ("hinge", "slide"):
            out.append(f"facts.articulations.{name}.type must be hinge or slide")
        if not isinstance(a.get("body"), str) or not (a.get("root") is None or isinstance(a.get("root"), str)):
            out.append(f"facts.articulations.{name}.body/root missing")
        r = a.get("range", "missing")
        if not (r is None or (isinstance(r, list) and len(r) == 2 and all(is_num(x) for x in r))):
            out.append(f"facts.articulations.{name}.range must be null or [lo, hi]")
        if not intervals_ok(a.get("move_s"), last):
            out.append(f"facts.articulations.{name}.move_s missing or not a list of intervals")
    if not (f.get("min_contact_dist_mm") is None or is_num(f.get("min_contact_dist_mm"))):
        out.append("facts.min_contact_dist_mm must be a number or null")
    if "min_contact_dist_mm" not in f:
        out.append("facts.min_contact_dist_mm missing")
    pf = f.get("penetration_frames")
    if not (isinstance(pf, list) and all(is_int(k) and k >= 0 for k in pf)):
        out.append("facts.penetration_frames missing or not a list of frame indices")
    return out


# ----------------------------------------------------------------------------------------------- claims and verbs
def resolve_joint(c, arts):
    """(joint name, None) or (None, why) for a joint claim: the joint is named in target (joint or body name), or in
    object when target is null; object must be the joint, its body or its free-object root."""
    key = c["target"] if c["target"] is not None else c["object"]
    if key in arts:
        j = key
    else:
        cands = sorted(n for n, a in arts.items() if a["body"] == key)
        if len(cands) != 1:
            return None, (f"'{key}' is the body of several joints {cands}; name the joint" if cands else
                          f"'{key}' is neither a measured non-robot joint nor the body of one (have "
                          f"{sorted((n, a['body']) for n, a in arts.items())})")
        j = cands[0]
    a = arts[j]
    if c["object"] not in (j, a["body"], a["root"]):
        return None, f"object must be the joint '{j}', its body '{a['body']}' or its free-object root '{a['root']}'"
    return j, None


def check_claim(c, facts):
    """('ok' | 'fail' | 'review', message) for one claim against the facts of the named object or joint."""
    t, obj, tgt = c["type"], c["object"], c["target"]
    tag = f"claim {t}({obj}" + (f" -> {tgt})" if tgt is not None else ")")
    objs, arts = facts["objects"], facts["articulations"]
    if t in JOINT_CLAIMS or (t == "still" and (tgt is not None or obj not in objs)):
        j, why = resolve_joint(c, arts)
        if j is None:
            return "fail", f"{tag}: {why}"
        a = arts[j]
        unit = "rad" if a["type"] == "hinge" else "m"
        if t == "still":
            span = a["max"] - a["min"]
            ok = span < JOINT_CHANGE_MIN
            return ("ok" if ok else "fail"), f"{tag}: joint {j} max - min = {span:.4f} {unit} (need < " \
                                             f"{JOINT_CHANGE_MIN})"
        if abs(a["change"]) < JOINT_CHANGE_MIN:
            return "fail", f"{tag}: joint {j} |change| = {abs(a['change']):.4f} {unit} < {JOINT_CHANGE_MIN} {unit}"
        return "review", f"{tag}: joint {j} change = {a['change']:+.4f} {unit}; the direction ({t}) is not checked " \
                         f"automatically"
    o = objs.get(obj)
    if o is None:
        return "fail", f"{tag}: '{obj}' is not a free object in facts (have {sorted(objs)})"
    if o["in_view_frac"] <= 0:
        return "fail", f"{tag}: the object's center is outside the image in every frame (in_view_frac = 0)"
    if t not in TARGET_REQUIRED and tgt is not None:
        return "fail", f"{tag}: target must be null for {t}"
    gripper = set(facts["gripper_bodies"])
    if t == "moves":
        ok, why = o["moved_cm"] >= MOVE_CM, f"moved_cm = {o['moved_cm']} (need >= {MOVE_CM})"
    elif t == "lift":
        ok, why = o["rise_cm"] >= LIFT_CM, f"rise_cm = {o['rise_cm']} (need >= {LIFT_CM})"
    elif t == "still":
        ok, why = o["moved_cm"] < STILL_CM, f"moved_cm = {o['moved_cm']} (need < {STILL_CM})"
    elif t == "grasp":
        ok, why = bool(o["grasp_s"]), f"grasp_s = {o['grasp_s']}"
    elif t == "touch":
        ok, why = bool(o["touch_s"]), f"touch_s = {o['touch_s']}"
    elif t == "release":
        held_end = sorted(gripper & set(o["end_supports"]))
        ok = bool(o["grasp_s"]) and not held_end
        why = f"grasp_s = {o['grasp_s']}, gripper bodies touching at the end = {held_end}"
    elif t in ("insert", "in"):
        ok, why = tgt in o["end_supports"], f"end_supports = {o['end_supports']}"
    elif t in ("place_on", "on"):
        when = "end" if t == "place_on" else "start"
        sup = o[f"{when}_supports"]
        if tgt not in sup:
            return "fail", f"{tag}: target not in {when}_supports = {sup}"
        tz = objs[tgt][f"{when}_pos_m"][2] if tgt in objs else \
            facts[f"{when}_support_pos_m"].get(tgt, [None] * 3)[2]
        if tz is None:
            return "fail", f"{tag}: no {when} position stored for target '{tgt}'"
        oz = o[f"{when}_pos_m"][2]
        ok, why = oz > tz, f"{when} center z: object {oz:.4f} m, target {tz:.4f} m"
    else:
        return "fail", f"{tag}: unknown claim type"
    return ("ok" if ok else "fail"), f"{tag}: {why}"


def scan_verbs(text):
    """([(lemma, form)], notes) for the action verbs in text. Adjective uses are skipped and noted."""
    tokens = re.findall(r"[a-z]+|[^\sa-z]", text.lower())
    form_to_lemma = {}
    for lemma, (forms, _) in VERBS.items():
        for f in forms:
            form_to_lemma[f] = lemma
    found, notes = [], []
    for i, tok in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok in ("let", "lets", "letting"):
            if nxt == "go":
                found.append(("let go", f"{tok} go"))
            continue
        lemma = form_to_lemma.get(tok)
        if lemma is None:
            continue
        if tok in ADJECTIVE_FORMS and nxt.isalpha() and nxt not in FUNCTION_WORDS:
            notes.append(f"'{tok} {nxt}': '{tok}' read as an adjective, not as a verb")
            continue
        if tok == "close" and nxt == "to":
            notes.append("'close to': not a verb")
            continue
        found.append((lemma, tok))
    return found, notes


# ----------------------------------------------------------------------------------------------- one line (no files)
FIELD_TYPES = {
    "schema_version": "int", "id": "str", "video": "str", "source": "str", "task": "str", "episode_key": "str",
    "split": "str", "camera": "str", "clip_start_s": "num_or_null", "evidence_type": "str", "facts": "dict_or_null",
    "scene_text": "str", "action_text": "str", "prompt": "str", "claims": "list", "prompt_made_by": "str",
    "visual_review": "dict_or_null", "sidecar_sha1": "str_or_null", "video_sha1": "str",
}


def validate_line(line, max_penetration_mm=MAX_PENETRATION_MM):
    """Checks that need no files. Returns (problems, review_reasons, notes): problems are hard failures; review
    reasons make the entry needs_visual_review unless visual_review.result == 'pass'."""
    if not isinstance(line, dict):
        return ["entry is not a JSON object"], [], []
    problems, review, notes = [], [], []
    for k, kind in FIELD_TYPES.items():
        if k not in line:
            problems.append(f"missing field {k}")
            continue
        v = line[k]
        ok = {"int": is_int(v), "str": isinstance(v, str), "num_or_null": v is None or is_num(v),
              "dict_or_null": v is None or isinstance(v, dict), "list": isinstance(v, list),
              "str_or_null": v is None or isinstance(v, str)}[kind]
        if not ok:
            problems.append(f"field {k} has the wrong type ({type(v).__name__})")
    if problems:
        return problems, review, notes
    if line["schema_version"] != SCHEMA_VERSION:
        problems.append(f"schema_version = {line['schema_version']} (want {SCHEMA_VERSION})")
    for k in ("id", "source", "task", "episode_key", "camera", "prompt_made_by", "video"):
        if not line[k].strip() or line[k] != line[k].strip():
            problems.append(f"field {k} is empty or has outer whitespace")
    if line["split"] not in SPLITS:
        problems.append(f"split = {line['split']!r} (want one of {SPLITS})")
    for k in ("scene_text", "action_text", "prompt"):
        problems += text_problems(k, line[k])
    if line["prompt"] != line["scene_text"] + " " + line["action_text"]:
        problems.append("prompt != scene_text + ' ' + action_text")
    if not SHA1.match(line["video_sha1"]):
        problems.append("video_sha1 is not a 40-digit hex sha1")
    vr = line["visual_review"]
    if vr is not None:
        if vr.get("result") not in ("pass", "fail"):
            problems.append("visual_review.result must be 'pass' or 'fail'")
        for k in ("reviewer", "note"):
            if not isinstance(vr.get(k), str) or not vr.get(k).strip():
                problems.append(f"visual_review.{k} must be a non-empty string")
        if vr.get("result") == "fail":
            problems.append(f"visual review failed: {vr.get('note')}")
    ev = line["evidence_type"]
    if ev not in EVIDENCE_TYPES:
        problems.append(f"evidence_type = {ev!r} (want one of {EVIDENCE_TYPES})")
        return problems, review, notes
    claims = line["claims"]
    claims_ok = True
    for i, c in enumerate(claims):
        if not (isinstance(c, dict) and set(c) == {"type", "object", "target"}):
            problems.append(f"claims[{i}] must be an object with exactly the keys type, object, target")
            claims_ok = False
        elif c["type"] not in CLAIM_TYPES:
            problems.append(f"claims[{i}].type = {c['type']!r} (want one of {CLAIM_TYPES})")
            claims_ok = False
        elif not isinstance(c["object"], str) or not c["object"]:
            problems.append(f"claims[{i}].object must be a body name")
            claims_ok = False
        elif c["type"] in TARGET_REQUIRED and (not isinstance(c["target"], str) or not c["target"]):
            problems.append(f"claims[{i}] ({c['type']}) needs a target name")
            claims_ok = False
        elif c["target"] is not None and not isinstance(c["target"], str):
            problems.append(f"claims[{i}].target must be a name or null")
            claims_ok = False
    if ev == "no_state":
        if line["facts"] is not None:
            problems.append("no_state entries must have facts: null")
        if claims:
            problems.append("no_state entries must have claims: [] (there are no facts to check them against)")
        review.append("evidence_type no_state: acceptance needs visual_review.result == 'pass'")
        return problems, review, notes
    # sim_state
    if line["clip_start_s"] is None:
        problems.append("clip_start_s must be a number for sim_state")
    if line["sidecar_sha1"] is None or not SHA1.match(line["sidecar_sha1"]):
        problems.append("sidecar_sha1 must be a 40-digit hex sha1 for sim_state")
    facts = line["facts"]
    if facts is None:
        problems.append("facts missing (null) for sim_state")
        return problems, review, notes
    fp = facts_problems(facts)
    if fp:
        return problems + fp, review, notes
    if claims_ok:
        for c in claims:
            status, msg = check_claim(c, facts)
            if status == "fail":
                problems.append(msg)
            elif status == "review":
                review.append(msg)
            else:
                notes.append(msg)
    covered_types = {c["type"] for c in claims if isinstance(c, dict)}
    verbs, vnotes = scan_verbs(line["action_text"])
    notes += vnotes
    for lemma, form in verbs:
        if not (VERBS[lemma][1] & covered_types):
            review.append(f"verb '{form}' is not covered by a claim (would need one of {sorted(VERBS[lemma][1])})"
                          if VERBS[lemma][1] else f"verb '{form}' has no automatic check")
    # penetration: recomputed from the per-pair list (pairs deeper than facts.penetration_tol_mm, 3 mm by default),
    # ignoring objects never in view (parked objects, audit M4); fail only if one is deeper than max_penetration_mm
    hidden = {n for n, o in facts["objects"].items() if o["in_view_frac"] <= 0}
    counted = [p for p in facts["penetrations"] if p[4] not in hidden and p[5] not in hidden]
    pen_frames = sorted({p[0] for p in counted})
    if pen_frames != sorted(facts["penetration_frames"]):
        problems.append("facts.penetration_frames does not match facts.penetrations")
    if hidden and len(counted) < len(facts["penetrations"]):
        notes.append(f"ignored {len(facts['penetrations']) - len(counted)} penetrating pairs of objects never in "
                     f"view {sorted(hidden)}")
    if max_penetration_mm < facts["penetration_tol_mm"]:
        problems.append(f"max_penetration_mm {max_penetration_mm} is below the facts' penetration tolerance "
                        f"{facts['penetration_tol_mm']} mm: rerender with a smaller penetration_tol_m")
    if counted:
        deepest = min(counted, key=lambda p: p[3])
        msg = (f"{len(pen_frames)} frames deeper than {facts['penetration_tol_mm']} mm; deepest {deepest[3]} mm "
               f"between {deepest[1]} and {deepest[2]} at frame {deepest[0]}")
        if deepest[3] < -max_penetration_mm:
            problems.append(f"penetration deeper than {max_penetration_mm} mm: {msg}")
        else:
            notes.append(f"penetration within {max_penetration_mm} mm: {msg}")
    return problems, review, notes


def status_of(problems, review, line):
    if problems:
        return "fail"
    if review and not (isinstance(line, dict) and isinstance(line.get("visual_review"), dict)
                       and line["visual_review"].get("result") == "pass"):
        return "needs_visual_review"
    return "pass"


# ----------------------------------------------------------------------------------------------- video format
def ffmpeg_exe(path=None):
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_video(path, ffmpeg=None, want=FORMAT):
    """(properties, problems). Two ffmpeg runs: (1) stream copy to framemd5 for the container, stream list and exact
    packet timestamps; (2) full decode to framemd5 with -v error -xerror for the decoded frame count. Any non-zero
    exit or decoder error message is a failure."""
    exe = ffmpeg_exe(ffmpeg)
    props, problems = {}, []
    r1 = subprocess.run([exe, "-hide_banner", "-nostdin", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "framemd5",
                         "-"], capture_output=True, text=True, timeout=300)
    if r1.returncode != 0:
        tail = r1.stderr.strip().splitlines()[-1:] or [""]
        return props, [f"ffmpeg could not read the packets (exit {r1.returncode}): {tail[0]}"]
    head = r1.stderr.split("Stream mapping:")[0]
    m = re.search(r"Input #0, ([^ ]+), from", head)
    props["container"] = m.group(1).rstrip(",") if m else None
    if not m or "mp4" not in m.group(1).split(","):
        problems.append(f"container {props['container']} (want mp4)")
    streams = re.findall(r"Stream #0:\d+[^:]*: (\w+): ([^\n]*)", head)
    props["streams"] = [s[0] for s in streams]
    if len(streams) != 1 or streams[0][0] != "Video":
        problems.append(f"streams {props['streams']} (want exactly one video stream)")
    video = [s[1] for s in streams if s[0] == "Video"]
    if video:
        v = video[0]
        props["codec"] = v.split()[0].rstrip(",")
        m = re.search(r", (\w+)(\([^)]*\))?, (\d+)x(\d+)", v)
        if m:
            props["pix_fmt"], props["width"], props["height"] = m.group(1), int(m.group(3)), int(m.group(4))
    tb, sar, pts, dur = None, None, [], []
    for ln in r1.stdout.splitlines():
        if ln.startswith("#tb 0:"):
            tb = Fraction(ln.split(":", 1)[1].strip())
        elif ln.startswith("#sar 0:"):
            sar = ln.split(":", 1)[1].strip()
        elif ln and not ln.startswith("#"):
            parts = [p.strip() for p in ln.split(",")]
            pts.append(int(parts[2]))
            dur.append(int(parts[3]))
    props["sar"] = sar
    if sar not in ("0/1", "1/1", None):
        problems.append(f"sample aspect ratio {sar} (want square pixels)")
    props["packets"] = len(pts)
    pts = sorted(pts)
    steps = sorted({b - a for a, b in zip(pts, pts[1:])})
    if tb is None or len(pts) < 2 or len(steps) != 1 or steps[0] <= 0:
        problems.append(f"packet timestamps are not evenly spaced (time base {tb}, steps {steps[:5]})")
        props["fps"] = None
    else:
        fps = 1 / (steps[0] * tb)
        props["fps"] = f"{fps.numerator}/{fps.denominator}"
        if fps != want["fps"]:
            problems.append(f"fps {props['fps']} (want {want['fps'].numerator}/{want['fps'].denominator})")
        if set(dur) != {steps[0]}:
            problems.append(f"packet durations {sorted(set(dur))[:5]} differ from the timestamp step {steps[0]}")
    for k in ("codec", "pix_fmt", "width", "height"):
        if props.get(k) != want[k]:
            problems.append(f"{k} {props.get(k)} (want {want[k]})")
    r2 = subprocess.run([exe, "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
                         "-fps_mode", "passthrough", "-f", "framemd5", "-"], capture_output=True, text=True,
                        timeout=600)
    frames = [ln for ln in r2.stdout.splitlines() if ln and not ln.startswith("#")]
    props["frames_decoded"] = len(frames)
    if r2.returncode != 0 or r2.stderr.strip():
        problems.append(f"decoding failed (exit {r2.returncode}): {r2.stderr.strip()[:200]}")
    if len(frames) != want["frames"]:
        problems.append(f"decoded {len(frames)} frames (want {want['frames']})")
    sizes = {int(ln.split(",")[4]) for ln in frames}
    if frames and sizes != {want["width"] * want["height"] * 3 // 2}:
        problems.append(f"decoded frame sizes {sorted(sizes)} do not match {want['pix_fmt']} at "
                        f"{want['width']}x{want['height']}")
    return props, problems


# ----------------------------------------------------------------------------------------------- files of one entry
def resolve_inside(root_real, rel):
    """(real path, problem) of a manifest path; it must be a normalized relative path inside root."""
    if os.path.isabs(rel) or rel != os.path.normpath(rel) or rel.startswith("..") or "\\" in rel:
        return None, f"path {rel!r} must be a normalized relative path"
    p = os.path.realpath(os.path.join(root_real, rel))
    if os.path.commonpath([root_real, p]) != root_real:
        return None, f"path {rel!r} resolves outside the dataset root"
    return p, None


def file_problems(root_real, line, ffmpeg=None, check_format=True):
    """Hard problems of the files of one entry (assumes validate_line found no type problems)."""
    out = []
    video, why = resolve_inside(root_real, line["video"])
    if why:
        return [why], {}
    if not os.path.isfile(video):
        return [f"video {line['video']} not found"], {}
    if not video.endswith(".mp4"):
        out.append("video file must end with .mp4")
    stem = video[:-4]
    if not os.path.isfile(stem + "_first.png"):
        out.append("missing ID_first.png next to the video")
    if sha1_file(video) != line["video_sha1"]:
        out.append("video_sha1 does not match the video file")
    sidecar = stem + ".json"
    have_sidecar = os.path.isfile(sidecar)
    if line["evidence_type"] == "sim_state" or line["sidecar_sha1"] is not None:
        if not have_sidecar:
            out.append("missing ID.json next to the video")
        else:
            if sha1_file(sidecar) != line["sidecar_sha1"]:
                out.append("sidecar_sha1 does not match ID.json")
            try:
                with open(sidecar) as fh:
                    meta = json.load(fh)
                out += sidecar_problems(meta, line)
            except (ValueError, KeyError, TypeError) as e:
                out.append(f"ID.json unreadable or incomplete: {e!r}")
    props = {}
    if check_format:
        props, fp = probe_video(video, ffmpeg)
        out += fp
    return out, props


def sidecar_problems(meta, line):
    out = []
    if meta.get("schema_version") != SCHEMA_VERSION:
        out.append(f"ID.json schema_version = {meta.get('schema_version')} (want {SCHEMA_VERSION}; rerender with "
                   f"simclip v2)")
        return out
    v = meta["video"]
    if meta["id"] != line["id"]:
        out.append(f"ID.json id {meta['id']!r} != manifest id")
    if v["camera"] != line["camera"]:
        out.append(f"ID.json camera {v['camera']!r} != manifest camera {line['camera']!r}")
    if v["frames"] != FORMAT["frames"] or Fraction(v["fps"]).limit_denominator(1000) != FORMAT["fps"] or \
            (v["width"], v["height"]) != (FORMAT["width"], FORMAT["height"]):
        out.append(f"ID.json video {v['frames']} frames at {v['fps']} fps, {v['width']}x{v['height']} "
                   f"(want {FORMAT['frames']} at 24, 832x480)")
    if line["evidence_type"] == "sim_state":
        cs = meta["episode"]["clip_start_s"]
        if line["clip_start_s"] is None or abs(cs - line["clip_start_s"]) > 5e-4:
            out.append(f"ID.json clip_start_s {cs} != manifest {line['clip_start_s']}")
        mf, sf = line["facts"], meta.get("facts")
        if mf != sf:
            mo, so = set((mf or {}).get("objects", {})), set((sf or {}).get("objects", {}))
            out.append("facts differ from ID.json" + (f" (objects: manifest {sorted(mo)}, ID.json {sorted(so)})"
                                                      if mo != so else " (same objects, different values)"))
    return out


# ----------------------------------------------------------------------------------------------- whole manifest
def read_manifests(paths):
    """[(where, line or None, parse problem or None)] for every non-empty line of every file."""
    out = []
    for path in paths:
        with open(path) as fh:
            for n, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                where = f"{os.path.basename(path)}:{n}"
                try:
                    out.append((where, json.loads(raw), None))
                except ValueError as e:
                    out.append((where, None, f"invalid JSON: {e}"))
    return out


def cross_entry_problems(entries):
    """Adds problems for duplicates and split leakage. entries: list of dicts with keys line, problems, video_real."""
    def mark(key_fn, what):
        groups = {}
        for e in entries:
            k = key_fn(e)
            if k is not None:
                groups.setdefault(k, []).append(e)
        for k, es in groups.items():
            if len(es) > 1:
                for e in es:
                    e["problems"].append(f"duplicate {what} {k} ({len(es)} entries: {[x['where'] for x in es]})")

    ok = [e for e in entries if isinstance(e["line"], dict)]
    mark(lambda e: e["line"].get("id") if isinstance(e["line"].get("id"), str) else None, "id")
    mark(lambda e: e.get("video_real") or (e["line"].get("video") if isinstance(e["line"].get("video"), str) else None),
         "video")
    mark(lambda e: (e["line"].get("episode_key"), e["line"].get("camera"), e["line"].get("clip_start_s"))
         if all(isinstance(e["line"].get(k), (str, int, float)) for k in ("episode_key", "camera", "clip_start_s"))
         else None, "(episode_key, camera, clip_start_s)")
    splits = {}
    for e in ok:
        k, s = e["line"].get("episode_key"), e["line"].get("split")
        if isinstance(k, str) and s in SPLITS:
            splits.setdefault(k, set()).add(s)
    conflicts = {k: sorted(s) for k, s in splits.items() if len(s) > 1}
    for e in ok:
        k = e["line"].get("episode_key")
        if k in conflicts:
            e["problems"].append(f"episode_key {k} appears in several splits {conflicts[k]}")
    return conflicts


def select_quota(entries, n):
    """Exactly n entries: episodes in sorted episode_key order, all entries of an episode or none. None if
    impossible."""
    groups = {}
    for e in entries:
        groups.setdefault(e["line"]["episode_key"], []).append(e)
    chosen = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda e: (e["line"]["camera"], e["line"]["clip_start_s"] or 0.0,
                                               e["line"]["id"]))
        if len(chosen) + len(g) <= n:
            chosen += g
        if len(chosen) == n:
            return chosen
    return None


def sort_key(e):
    l = e["line"]
    return (l["source"], l["episode_key"], l["camera"], l["clip_start_s"] or 0.0, l["id"])


def run_check(root, manifest_paths, max_penetration_mm=MAX_PENETRATION_MM, quotas=None, ffmpeg=None,
              check_format=True):
    """Check all entries and export the CSVs. Returns (report, exit_code)."""
    root_real = os.path.realpath(os.path.expanduser(root))
    entries = []
    for where, line, perr in read_manifests(manifest_paths):
        e = {"where": where, "line": line, "problems": [], "review": [], "notes": [], "format": {}}
        entries.append(e)
        if perr:
            e["problems"].append(perr)
            continue
        try:
            p, r, n = validate_line(line, max_penetration_mm)
            e["problems"] += p
            e["review"] += r
            e["notes"] += n
            if not any(x.startswith(("missing field", "field ")) for x in p):
                real, _ = resolve_inside(root_real, line["video"])
                e["video_real"] = real
                fp, props = file_problems(root_real, line, ffmpeg, check_format)
                e["problems"] += fp
                e["format"] = props
        except Exception as ex:  # one malformed entry must never stop the run
            e["problems"].append(f"checker error: {ex!r}")
    conflicts = cross_entry_problems(entries)
    for e in entries:
        e["status"] = status_of(e["problems"], e["review"], e["line"])

    passing = [e for e in entries if e["status"] == "pass"]
    by_split = {s: sorted([e for e in passing if e["line"]["split"] == s], key=sort_key) for s in SPLITS}
    quota_report, quota_errors = {}, []
    if quotas:
        train = by_split["train"]
        selected = []
        sources = sorted({e["line"]["source"] for e in train} | set(quotas))
        for src in sources:
            pool = [e for e in train if e["line"]["source"] == src]
            if src in quotas:
                chosen = select_quota(pool, quotas[src])
                if chosen is None:
                    quota_errors.append(f"source {src}: cannot select exactly {quotas[src]} passing train clips "
                                        f"({len(pool)} pass, in {len({e['line']['episode_key'] for e in pool})} "
                                        f"episodes)")
                    chosen = []
                quota_report[src] = {"requested": quotas[src], "passing": len(pool), "selected": len(chosen)}
                selected += chosen
            else:
                selected += pool
        by_split["train"] = sorted(selected, key=sort_key)
    for e in by_split["train"]:
        e["selected_train"] = True

    exported = {}
    if not quota_errors:
        seen = {}
        for s in SPLITS:
            for e in by_split[s]:
                seen.setdefault(e["line"]["episode_key"], set()).add(s)
        assert all(len(v) == 1 for v in seen.values()), "an episode reached two exported splits"
        for s in SPLITS:
            path = os.path.join(root_real, f"metadata_{s}.csv")
            tmp = path + ".tmp"
            with open(tmp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["video", "prompt"])
                w.writeheader()
                w.writerows({"video": e["line"]["video"], "prompt": e["line"]["prompt"]} for e in by_split[s])
            os.replace(tmp, path)
            exported[s] = len(by_split[s])

    summary = {"by_source": {}, "by_split": {}}
    for e in entries:
        line = e["line"] if isinstance(e["line"], dict) else {}
        src = line.get("source") if isinstance(line.get("source"), str) else "(unknown)"
        spl = line.get("split") if line.get("split") in SPLITS else "(unknown)"
        for table, key in ((summary["by_source"], src), (summary["by_split"], spl)):
            row = table.setdefault(key, {"total": 0, "pass": 0, "needs_visual_review": 0, "fail": 0,
                                         "exported": 0})
            row["total"] += 1
            row[e["status"]] += 1
            exported_here = e["status"] == "pass" and not quota_errors and \
                (spl != "train" or e.get("selected_train", False))
            row["exported"] += int(exported_here)
    report = {
        "checker": "check_dataset v2", "root": root_real, "manifests": [os.path.relpath(p, root_real)
                                                                       for p in manifest_paths],
        "settings": {"max_penetration_mm": max_penetration_mm, "quotas": quotas or {}, "check_format": check_format,
                     "format": {k: str(v) for k, v in FORMAT.items()},
                     "thresholds": {"MOVE_CM": MOVE_CM, "LIFT_CM": LIFT_CM, "STILL_CM": STILL_CM,
                                    "JOINT_CHANGE_MIN": JOINT_CHANGE_MIN}},
        "summary": summary, "split_conflicts": conflicts, "quota": quota_report, "quota_errors": quota_errors,
        "exported": exported,
        "entries": [{"where": e["where"], "id": (e["line"] or {}).get("id") if isinstance(e["line"], dict) else None,
                     "source": (e["line"] or {}).get("source") if isinstance(e["line"], dict) else None,
                     "split": (e["line"] or {}).get("split") if isinstance(e["line"], dict) else None,
                     "status": e["status"], "selected_train": e.get("selected_train", False),
                     "reasons": e["problems"], "needs_review": e["review"], "notes": e["notes"],
                     "format": e["format"]} for e in entries],
    }
    tmp = os.path.join(root_real, "check_report.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(report, fh, indent=1)
    os.replace(tmp, os.path.join(root_real, "check_report.json"))
    return report, (1 if quota_errors else 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--manifest", action="append", default=None,
                   help="manifest file (relative to root or absolute); repeat; default ROOT/manifest*.jsonl")
    p.add_argument("--quota", action="append", default=[], metavar="SOURCE=N")
    p.add_argument("--max_penetration_mm", type=float, default=MAX_PENETRATION_MM,
                   help="fail if a contact (objects in view) is deeper than this (default 10 mm)")
    p.add_argument("--ffmpeg", default=None, help="ffmpeg binary (default: the one bundled with imageio-ffmpeg)")
    a = p.parse_args(argv)
    root = os.path.expanduser(a.root)
    if a.manifest:
        paths = [m if os.path.isabs(m) else os.path.join(root, m) for m in a.manifest]
    else:
        paths = sorted(glob.glob(os.path.join(root, "manifest*.jsonl")))
    quotas = {}
    for q in a.quota:
        src, n = q.split("=")
        quotas[src] = int(n)
    report, code = run_check(root, paths, a.max_penetration_mm, quotas, a.ffmpeg)
    print("manifests:", report["manifests"])
    for src, row in sorted(report["summary"]["by_source"].items()):
        print(f"source {src}: {row}")
    for spl, row in sorted(report["summary"]["by_split"].items()):
        print(f"split {spl}: {row}")
    if report["split_conflicts"]:
        print("episodes in several splits (all their entries fail):", report["split_conflicts"])
    for err in report["quota_errors"]:
        print("QUOTA ERROR:", err)
    print("exported:", report["exported"] or "nothing (quota error)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
