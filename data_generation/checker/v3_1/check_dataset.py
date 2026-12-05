"""Check every clip of a dataset (manifest schema 3) and export one exact, hashed dataset revision.

Version 3, after the second audit reviews/astra_review_2_v2_samples.md (H1, H2, M3-M7 and its lower-priority list).
Version 3.1 (2026-11-19, see CHANGES.md): close/open tolerance = min(5 % of the range, 1 cm slide, 0.05 rad hinge).
The renderer is unchanged (simclip v2): ID.mp4, ID_first.png and ID.json (sidecar schema 2) are final, and v3 reads
the per-frame evidence stored in ID.json (object positions, joint values, touching body pairs). Standard library only
(numpy is used for the PNG comparison if it is installed); ffmpeg from --ffmpeg, else imageio-ffmpeg, else PATH.

Usage:
    python check_dataset.py --root ROOT --manifests manifest_mimicgen.jsonl manifest_libero.jsonl ... \
        (--allocation alloc.json | --check-only) [--reviews r1.jsonl ...] [--out DIR] [--ffmpeg PATH]

Status of each entry (one bad entry never stops the run):
    pass          every check holds, and every statement that needs a review is covered by a valid review record
    needs_review  no hard failure, but some statement needs a review that no valid review record covers
    fail          at least one hard failure (all reasons are listed), or a covering review has verdict "fail"

Checks per entry
    schema    schema_version 3; all fields with the right types; no placeholders; prompt == scene_text + " " +
              action_text; template_id, template_variant, variant_conditions, unmeasured (see below)
    facts     complete fact schema, finite values in valid ranges, the fixed policy (touch 1 mm, penetration list
              3 mm, joint speed 0.01) and a 5.0 s clip
    evidence  ID.json holds the per-frame evidence (positions, joint values, contacts, frames, settings) with 121
              finite entries each; facts recomputed from it (positions, motion, view fraction, touch_s and grasp_s,
              joint statistics, penetration pairs) must agree
    claims    every claim holds for the named object or joint (CLAIM_RULES_DOC); endpoint claims use the last 0.25 s
    text      scan of the FULL prompt (scan_prompt): every verb and relation word must be covered by a claim type or
              its item must be listed in `unmeasured`; "X, then Y" is checked against the measured event times
    reviews   every `unmeasured` item, every claim type in REVIEW_CLAIMS, no_state evidence and template warnings
              need a valid review record (reviews.jsonl, see REVIEW_DOC)
    physics   no contact deeper than --max_penetration_mm (10 mm) except with objects never in view
    files     paths inside ROOT; sha1 of video and ID.json; ID.json identity (id, camera, 121 frames, exactly 24 fps,
              832x480, clip_start_s, facts); ID_first.png == decoded frame 0 of the MP4 (PNG_DOC)
    format    one h264 yuv420p 832x480 video stream (only the "Input #0" block of the ffmpeg banner is parsed), packet
              timestamps exactly 1/24 s apart, 121 frames decoded without errors
Checks across entries (typed keys only): duplicate id, video path, video content (sha1) and (episode_key, camera,
clip_start_s) fail every entry involved; an episode_key in two splits fails every entry of that episode.

Export (--allocation, see ALLOCATION_DOC): exact train counts per source (optionally per task and camera), whole
episodes, exact feasibility search. Outputs in --out (default ROOT): metadata_train/val/test.csv (video,prompt),
check_report.json and dataset_revision.json (allocation, counts, unique episodes, sha256 of CSVs, report, manifests,
reviews, allocation and this checker). Old CSVs and the old revision are removed first; if anything fails, no CSV
and no revision is left. --check-only writes only check_report.json and never touches CSVs.
Exit codes: 0 export written (or, with --check-only, every entry passes); 1 not; 2 usage error.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from fractions import Fraction

CHECKER_VERSION = "check_dataset v3.1"
MANIFEST_SCHEMA = 3
SIDECAR_SCHEMA = 2  # simclip v2 sidecars are final
SPLITS = ("train", "val", "test")
EVIDENCE_TYPES = ("sim_state", "no_state")
FORMAT = {"codec": "h264", "pix_fmt": "yuv420p", "width": 832, "height": 480, "fps": Fraction(24, 1), "frames": 121}
NFRAMES = 121
FPS = 24
DT = 1.0 / FPS
LAST_FRAME_S = 5.0

# Fixed policy of the v2 renderer: facts must have been measured with these settings.
POLICY = {"touch_tol_mm": 1.0, "penetration_tol_mm": 3.0, "joint_speed_tol": 0.01}
POLICY_SETTINGS = {"touch_tol_m": 0.001, "penetration_tol_m": 0.003, "joint_speed_tol": 0.01}
MAX_PENETRATION_MM = 10.0

# Claim thresholds.
MOVE_CM = 2.0            # moves: moved_cm >= 2
LIFT_CM = 2.0            # lift: rise_cm >= 2
STILL_CM = 1.0           # still (object): moved_cm < 1
LOWER_CM = 2.0           # lower_onto: highest center height minus end height >= 2 cm
JOINT_CHANGE_MIN = 0.01  # joints: rad or m
END_REST_S = 0.25        # endpoint window: the last 0.25 s (frames 114..120)
REST_SPEED_CM_S = 2.0    # place_on: end speed below 2 cm/s
REST_DZ_MM = 3.0         # place_on without attributable contacts: height constant within 3 mm over the window
JOINT_LIMIT_FRAC = 0.05  # close/open complete: within tol of the named limit, tol = min(5 % of the joint range,
JOINT_LIMIT_ABS = {"slide": 0.01, "hinge": 0.05}  # 1 cm for slide joints, 0.05 rad for hinge joints) (v3.1)
STILL_AT_START_S = 0.5   # still_at_start: at least 0.5 s of held (padding) state at the clip start
ONSET_CM = 1.0           # event time of moves / lift: first frame 1 cm from the start / above the earlier low point
ORDER_TOL_S = 0.25       # "X, then Y": Y's event may start at most 0.25 s before X's
MIN_TEMPLATE_REVIEW_CLIPS = 5
# PNG check (PNG_DOC): ID_first.png vs frame 0 decoded from the MP4 with the same ffmpeg, both as 8-bit RGB.
PNG_MEAN_TOL = 1.0       # mean |difference| must be < 1 level (= 1/255 of full scale)
PNG_BIG_LEVELS = 2       # and at most PNG_BIG_FRAC of the values may differ by more than 2 levels
PNG_BIG_FRAC = 0.001
PNG_DOC = """Measured on the 16 sample clips: frame 0 decoded by FFmpeg 6.1.1, 7.0.2 and 9.0.2 equals ID_first.png
exactly (difference 0 in every value), while frame 60 of the same clip differs by 2.35 to 20.6 levels on average.
The tolerance (mean < 1 level, at most 0.1 % of values off by > 2 levels) admits a +-1 level difference of another
YUV->RGB conversion and rejects a stale or unrelated image or a local corruption of more than 0.1 % of the values."""

# ----------------------------------------------------------------------------------------------- claims
OBJECT_CLAIMS = ("moves", "lift", "grasp", "touch", "still", "held_at_start", "held_at_end", "release", "place_on",
                 "lower_onto", "on", "insert", "in")
JOINT_ONLY_CLAIMS = ("open", "close", "opening", "closing", "press", "turn")
LIMIT_CLAIMS = ("open", "close", "opening", "closing")
CLAIM_TYPES = OBJECT_CLAIMS + JOINT_ONLY_CLAIMS + ("still_at_start",)
RELATION_CLAIMS = ("place_on", "lower_onto", "on", "insert", "in")
START_STATE_CLAIMS = ("on", "held_at_start", "still_at_start")  # states at frame 0: only the earlier side of 'then'
IN_PROGRESS_TYPE = {"open": "opening", "close": "closing"}
END_STATE = {"open": "open", "close": "closed", "opening": "open", "closing": "closed"}
REVIEW_CLAIMS = {
    "open": "which joint limit means open is not measured", "close": "which joint limit means closed is not measured",
    "opening": "which joint limit means open is not measured",
    "closing": "which joint limit means closed is not measured",
    "press": "the direction of the joint motion is not measured", "turn": "the direction is not measured",
    "insert": "insertion geometry is not measured (contact only)", "in": "containment is not measured (contact only)",
    "release": "a drop also satisfies it", "on": "support direction is not measured (no contact normals stored)"}
CLAIM_RULES_DOC = """
Claim = {"type", "object", "target"} (+ "limit": "lo" | "hi" for open/close/opening/closing). Times in clip seconds.
Endpoint window W = the last 0.25 s (frames 114..120). Object claims name a free object (root body name in
facts.objects) whose center is in view in >= 1 frame; target: a body name, a free-object root, or a list of body
names (one physical part made of several bodies).
moves          moved_cm >= 2                     lift           rise_cm >= 2
still          moved_cm < 1                      touch          touch_s not empty
grasp          grasp_s not empty (>= 1 body on each finger of one hand in one frame)
held_at_start  grasped in the first frame        held_at_end    grasped in the last frame
release        grasped earlier and no gripper body touches it in W                               [needs review]
place_on       at the last frame it touches the target, its center is above the target's, no gripper body touches
               it, end speed < 2 cm/s, and it touches the target in every frame of W (if the contacts cannot be
               attributed to the target: center height constant within 3 mm and speed < 2 cm/s over W)
lower_onto     it touches the target at the last frame, its center is above the target's, and its highest center
               height in the clip is >= 2 cm above its end height (any end speed; it may still be held)
on             at the first frame it touches the target and its center is above the target's     [needs review]
insert, in     it touches the target at the last frame                                            [needs review]
Joint claims name a non-robot hinge/slide by its joint name or by the body it moves (in target, or in object with
target null). L = range[0] for limit "lo", range[1] for "hi"; tol = min(5 % of the range, 0.01 m for a slide joint,
0.05 rad for a hinge joint) (v3.1; v3 used 5 % alone, which is 5 cm for the MimicGen drawers with range [-1, 0] m).
close, open    |value - L| <= tol in the LAST frame (it may still be moving into the stop), and |value - L| >
               tol + 0.01 at some earlier frame
                                                                                                   [needs review]
closing, opening   the value moves toward L by >= 0.01 (net change) and the joint is NOT complete as above
                                                                                                   [needs review]
press, turn    |change| >= 0.01 rad or m                                                           [needs review]
still (joint)  max - min < 0.01 rad or m
still_at_start object "robot", target null: >= 0.5 s held state at the clip start (facts.pad_start_s and the
               per-frame source index)
"""


# ----------------------------------------------------------------------------------------------- small helpers
def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def is_str(x):
    return isinstance(x, str) and bool(x.strip()) and x == x.strip()


def _hash_file(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha1_file(path):
    return _hash_file(path, "sha1")


def sha256_file(path):
    return _hash_file(path, "sha256")


def prompt_sha1(prompt):
    """sha1 of the prompt text (UTF-8): the value a clip review record stores as prompt_sha1."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


SHA1 = re.compile(r"^[0-9a-f]{40}$")
PLACEHOLDER_WORDS = re.compile(r"\b(TODO|TBD|FIXME|XXX|SCENE|ACTION|PROMPT|PLACEHOLDER)\b")
PLACEHOLDER_ANY_CASE = re.compile(r"\b(todo|tbd|fixme|lorem ipsum)\b", re.I)
TEMPLATE_LEFTOVER = re.compile(r"\{[^{}]*\}|<[^<>]*>")


def text_problems(name, text):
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
    if not isinstance(v, list):
        return False
    prev = -1.0
    for iv in v:
        if not (isinstance(iv, list) and len(iv) == 2 and is_num(iv[0]) and is_num(iv[1])
                and 0 <= iv[0] <= iv[1] <= last + 1e-6 and iv[0] > prev):
            return False
        prev = iv[1]
    return True


def names_ok(v):
    return isinstance(v, list) and all(isinstance(s, str) and s for s in v)


def vec3_ok(v):
    return isinstance(v, list) and len(v) == 3 and all(is_num(x) for x in v)


def frame_of(t):
    return int(round(t * FPS))


def end_window_start():
    """First frame of the endpoint window (t >= 5.0 - 0.25 s)."""
    return int(math.ceil((LAST_FRAME_S - END_REST_S) * FPS - 1e-9))


def flags_from_intervals(ivs, n=NFRAMES):
    out = [False] * n
    for a, b in ivs:
        for k in range(frame_of(a), frame_of(b) + 1):
            if 0 <= k < n:
                out[k] = True
    return out


def intervals_from_flags(flags):
    """The renderer's rule: [[t_start, t_end], ...] of the runs of True (rounded to 1 ms)."""
    out, start = [], None
    for k, f in enumerate(flags):
        if f and start is None:
            start = k
        if not f and start is not None:
            out.append([round(start * DT, 3), round((k - 1) * DT, 3)])
            start = None
    if start is not None:
        out.append([round(start * DT, 3), round((len(flags) - 1) * DT, 3)])
    return out


# ----------------------------------------------------------------------------------------------- facts schema
OBJECT_NUMBERS = ("moved_cm", "lift_cm", "net_dz_cm", "speed_end_cm_s", "rise_cm", "in_view_frac")
OBJECT_INTERVALS = ("gripper_contact_s", "touch_s", "grasp_s")
OBJECT_NAMES = ("start_supports", "end_supports")
OBJECT_VECTORS = ("start_pos_m", "end_pos_m")
ART_NUMBERS = ("start", "end", "change", "min", "max")
TOP_NUMBERS = ("pad_start_s", "settle_skip_s", "last_frame_s", "touch_tol_mm", "penetration_tol_mm",
               "joint_speed_tol")


def facts_problems(f):
    """Hard problems of a sim_state facts dict: complete schema, finite values, valid ranges, the fixed policy."""
    if not isinstance(f, dict):
        return ["facts is not an object"]
    if not f:
        return ["facts is empty"]
    out = []
    for k in TOP_NUMBERS:
        if not is_num(f.get(k)):
            out.append(f"facts.{k} missing or not a finite number")
    if out:
        return out
    for k, v in POLICY.items():
        if abs(f[k] - v) > 1e-9:
            out.append(f"facts.{k} = {f[k]} (the dataset policy is {v}; the clip was rendered with other settings)")
    if abs(f["last_frame_s"] - LAST_FRAME_S) > 1e-6:
        out.append(f"facts.last_frame_s = {f['last_frame_s']} (want {LAST_FRAME_S})")
    if not 0 <= f["pad_start_s"] <= LAST_FRAME_S or f["settle_skip_s"] < 0:
        out.append("facts.pad_start_s outside [0, 5] or settle_skip_s < 0")
    last = LAST_FRAME_S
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
        bad = [k for k in OBJECT_NUMBERS if not is_num(o.get(k))]
        out += [f"facts.objects.{name}.{k} missing or not a finite number" for k in bad]
        if not bad:
            if min(o["moved_cm"], o["lift_cm"], o["rise_cm"], o["speed_end_cm_s"]) < 0:
                out.append(f"facts.objects.{name}: moved_cm, lift_cm, rise_cm and speed_end_cm_s must be >= 0")
            if not 0 <= o["in_view_frac"] <= 1:
                out.append(f"facts.objects.{name}.in_view_frac outside [0, 1]")
        for k in OBJECT_INTERVALS:
            if not intervals_ok(o.get(k), last):
                out.append(f"facts.objects.{name}.{k} missing or not sorted disjoint [t0, t1] intervals in [0, 5]")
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
            isinstance(p, list) and len(p) == 6 and is_int(p[0]) and 0 <= p[0] < NFRAMES and isinstance(p[1], str)
            and isinstance(p[2], str) and is_num(p[3]) and all(x is None or isinstance(x, str) for x in p[4:])
            for p in pens)):
        out.append("facts.penetrations missing or not [[frame, body1, body2, dist_mm, object1, object2], ...]")
    arts = f.get("articulations")
    if not isinstance(arts, dict):
        out.append("facts.articulations missing or not an object")
        arts = {}
    for name, a in arts.items():
        if not isinstance(a, dict):
            out.append(f"facts.articulations.{name} is not an object")
            continue
        bad = [k for k in ART_NUMBERS if not is_num(a.get(k))]
        out += [f"facts.articulations.{name}.{k} missing or not a finite number" for k in bad]
        if not bad and not (a["min"] - 1e-4 <= min(a["start"], a["end"]) and max(a["start"], a["end"]) <= a["max"] + 1e-4
                            and abs(a["change"] - (a["end"] - a["start"])) <= 2e-4):
            out.append(f"facts.articulations.{name}: start/end/min/max/change are inconsistent")
        if a.get("type") not in ("hinge", "slide"):
            out.append(f"facts.articulations.{name}.type must be hinge or slide")
        if not isinstance(a.get("body"), str) or not (a.get("root") is None or isinstance(a.get("root"), str)):
            out.append(f"facts.articulations.{name}.body/root missing")
        r = a.get("range", "missing")
        if not (r is None or (isinstance(r, list) and len(r) == 2 and all(is_num(x) for x in r) and r[0] < r[1])):
            out.append(f"facts.articulations.{name}.range must be null or [lo, hi] with lo < hi")
        if not intervals_ok(a.get("move_s"), last):
            out.append(f"facts.articulations.{name}.move_s missing or not a list of intervals")
    if "min_contact_dist_mm" not in f or not (f["min_contact_dist_mm"] is None or is_num(f["min_contact_dist_mm"])):
        out.append("facts.min_contact_dist_mm missing or not a number/null")
    pf = f.get("penetration_frames")
    if not (isinstance(pf, list) and all(is_int(k) and 0 <= k < NFRAMES for k in pf)):
        out.append("facts.penetration_frames missing or not a list of frame indices")
    return out


# ----------------------------------------------------------------------------------------------- sidecar evidence
def finger_groups_problems(fg, gripper_bodies):
    """Finger groups (hands -> fingers -> body-name prefixes) must be explicit, non-empty and non-overlapping, and
    every finger must match a gripper body (audit, lower-priority list: the 'None' fallback allowed any 2 bodies)."""
    if not (isinstance(fg, list) and fg):
        return ["settings.finger_groups must be a non-empty list of hands (null = 'any two bodies' is not allowed)"]
    fingers = []
    for h, hand in enumerate(fg):
        if not (isinstance(hand, list) and len(hand) >= 2):
            return [f"settings.finger_groups[{h}] must list >= 2 fingers"]
        for f in hand:
            if not (isinstance(f, list) and f and all(isinstance(p, str) and p for p in f)):
                return [f"settings.finger_groups[{h}] has an empty finger or a non-string prefix"]
            fingers.append(f)
    out = []
    for i, a in enumerate(fingers):
        for b in fingers[i + 1:]:
            if any(p.startswith(q) or q.startswith(p) for p in a for q in b):
                out.append(f"settings.finger_groups: fingers {a} and {b} overlap (a body could count for both)")
        if not any(g.startswith(tuple(a)) for g in gripper_bodies):
            out.append(f"settings.finger_groups: finger {a} matches no gripper body")
    return out


def evidence_problems(meta, facts):
    """The per-frame evidence that claims and recomputation use must be present and complete (audit M6)."""
    out = []
    n = NFRAMES

    def series(v, check):
        return isinstance(v, list) and len(v) == n and all(check(x) for x in v)

    fr = meta.get("frames")
    if not (isinstance(fr, dict) and series(fr.get("t_episode_s"), is_num) and series(fr.get("source_index"), is_num)
            and series(fr.get("interpolated"), lambda x: isinstance(x, bool))):
        out.append("ID.json frames.{t_episode_s, source_index, interpolated} missing or not 121 entries")
    objs = meta.get("objects")
    if not isinstance(objs, dict):
        out.append("ID.json objects (per-frame object evidence) missing")
        objs = {}
    for name in facts["objects"]:
        o = objs.get(name)
        if not (isinstance(o, dict) and series(o.get("center_world"), vec3_ok)
                and series(o.get("in_view"), lambda x: isinstance(x, bool))
                and series(o.get("depth_m"), is_num)
                and series(o.get("pixel"), lambda x: x is None or (isinstance(x, list) and len(x) == 2
                                                                    and all(is_num(u) for u in x)))):
            out.append(f"ID.json objects.{name}: center_world/in_view/depth_m/pixel missing or not 121 finite entries")
    av = meta.get("articulation_values")
    for name in facts["articulations"]:
        if not (isinstance(av, dict) and series(av.get(name), is_num)):
            out.append(f"ID.json articulation_values.{name} missing or not 121 finite values")
    if not series(meta.get("contacts"), lambda fr_: isinstance(fr_, list) and all(
            isinstance(p, list) and len(p) == 3 and isinstance(p[0], str) and isinstance(p[1], str) and is_num(p[2])
            for p in fr_)):
        out.append("ID.json contacts missing or not 121 lists of [body1, body2, dist_mm]")
    if not series(meta.get("min_contact_per_frame"), lambda x: x is None or (
            isinstance(x, list) and len(x) == 3 and isinstance(x[0], str) and isinstance(x[1], str) and is_num(x[2]))):
        out.append("ID.json min_contact_per_frame missing or not 121 entries")
    st = meta.get("settings")
    if not isinstance(st, dict):
        out.append("ID.json settings missing")
    else:
        for k, v in POLICY_SETTINGS.items():
            if not (is_num(st.get(k)) and abs(st[k] - v) <= 1e-12):
                out.append(f"ID.json settings.{k} = {st.get(k)} (the dataset policy is {v})")
        out += finger_groups_problems(st.get("finger_groups"), facts["gripper_bodies"])
    sc = meta.get("state_checks")
    if not (isinstance(sc, dict) and sc.get("finite") is True):
        out.append("ID.json state_checks missing or not finite")
    cam = meta.get("camera")
    if not (isinstance(cam, dict) and all(is_num(cam.get(k)) for k in ("fx", "fy", "cx", "cy"))):
        out.append("ID.json camera intrinsics missing")
    return out


def is_grasp(touched, finger_groups):
    """The renderer's rule: >= 1 touching body on EACH finger of some hand."""
    return any(all(any(b.startswith(tuple(f)) for b in touched) for f in hand) for hand in finger_groups)


class Evidence:
    """Per-frame evidence of one sim_state clip (ID.json): object centers (m), joint values, touching body pairs."""

    def __init__(self, meta, facts):
        self.facts = facts
        self.pos = {nm: [tuple(p) for p in meta["objects"][nm]["center_world"]] for nm in facts["objects"]}
        self.in_view = {nm: list(meta["objects"][nm]["in_view"]) for nm in facts["objects"]}
        self.art = {j: list(meta["articulation_values"][j]) for j in facts["articulations"]}
        self.contacts = [[(a, b, d) for a, b, d in fr] for fr in meta["contacts"]]
        self.min_contact = meta["min_contact_per_frame"]
        self.grip = set(facts["gripper_bodies"])
        self.fingers = meta["settings"]["finger_groups"]
        self.source_index = list(meta["frames"]["source_index"])
        self.obj_of = {nm: nm for nm in facts["objects"]}  # body -> free-object root (roots and penetration pairs)
        for p in facts["penetrations"]:
            for b, o in ((p[1], p[4]), (p[2], p[5])):
                if o is not None:
                    self.obj_of.setdefault(b, o)
        self.w0 = end_window_start()
        self._verified = {}
        self.visible = {b for fr in self.contacts for a, c, _ in fr for b in (a, c)}  # bodies seen in any contact

    def bodies(self, name):
        return {name} | {b for b, o in self.obj_of.items() if o == name}

    def support_mismatch(self, obj):
        """[(frame, name, 'missing' | 'extra')] where the supports in the facts and the per-frame contacts disagree at
        the first and last frame. Objects whose root body never appears in a contact (several bodies, e.g. a machine
        made of parts) cannot be attributed and give None."""
        if obj not in self.visible:
            return None
        out, objs = [], self.facts["objects"]
        for k, key in ((0, "start_supports"), (NFRAMES - 1, "end_supports")):
            part = self.partners(k, self.bodies(obj))
            labels = part | {self.obj_of[p] for p in part if p in self.obj_of}
            sup = set(objs[obj][key])
            for s in sorted(sup - labels):
                if s in objs and s not in self.visible:
                    continue  # support named by the root of a several-body object whose part bodies are unknown
                out.append((k, s, "missing"))
            out += [(k, p, "extra") for p in sorted(part - sup)]
        return out

    def partners(self, k, bodies):
        out = set()
        for a, b, _ in self.contacts[k]:
            if a in bodies and b not in bodies:
                out.add(b)
            elif b in bodies and a not in bodies:
                out.add(a)
        return out

    def verified(self, obj):
        """True if the per-frame contacts of obj can be attributed (support_mismatch is an empty list)."""
        if obj not in self._verified:
            self._verified[obj] = self.support_mismatch(obj) == []
        return self._verified[obj]

    def touch_flags(self, obj):
        bodies = self.bodies(obj)
        return [bool(self.partners(k, bodies) & self.grip) for k in range(NFRAMES)]

    def grasp_flags(self, obj):
        bodies = self.bodies(obj)
        return [is_grasp(self.partners(k, bodies) & self.grip, self.fingers) for k in range(NFRAMES)]

    def target_names(self, target):
        names = set()
        for t in (target if isinstance(target, list) else [target]):
            names |= self.bodies(t) if t in self.facts["objects"] else {t}
        return names

    def contact_flags(self, obj, target):
        bodies, tn = self.bodies(obj), self.target_names(target)
        return [any((a in bodies and b in tn) or (b in bodies and a in tn) for a, b, _ in self.contacts[k])
                for k in range(NFRAMES)]

    def z(self, obj):
        return [p[2] for p in self.pos[obj]]

    def speeds_cm_s(self, obj, k0=0):
        p = self.pos[obj]
        return [math.dist(p[k], p[k + 1]) / DT * 100 for k in range(k0, NFRAMES - 1)]


def recompute_problems(ev):
    """Facts recomputed from the per-frame evidence must agree with the stored facts (audit M6). Positions in ID.json
    are rounded to 1e-5 m, joint values to 1e-6, facts to 0.01 cm / 1e-4: the tolerances cover that rounding."""
    out, f = [], ev.facts
    for nm, o in f["objects"].items():
        p = ev.pos[nm]
        z = [q[2] for q in p]
        disp = [math.dist(q, p[0]) for q in p]
        runmin, rise = z[0], 0.0
        for zz in z:
            runmin = min(runmin, zz)
            rise = max(rise, zz - runmin)
        got = {"moved_cm": max(disp) * 100, "lift_cm": (max(z) - z[0]) * 100, "rise_cm": rise * 100,
               "net_dz_cm": (z[-1] - z[0]) * 100, "speed_end_cm_s": math.dist(p[-1], p[-2]) / DT * 100}
        tol = {"speed_end_cm_s": 0.06}
        for k, v in got.items():
            if abs(v - o[k]) > tol.get(k, 0.012):
                out.append(f"facts.objects.{nm}.{k} = {o[k]} but the per-frame positions give {v:.4f}")
        for k, q in (("start_pos_m", p[0]), ("end_pos_m", p[-1])):
            if max(abs(a - b) for a, b in zip(o[k], q)) > 1.1e-4:
                out.append(f"facts.objects.{nm}.{k} differs from the per-frame positions")
        frac = round(sum(ev.in_view[nm]) / NFRAMES, 3)
        if abs(frac - o["in_view_frac"]) > 1e-9:
            out.append(f"facts.objects.{nm}.in_view_frac = {o['in_view_frac']} but in_view gives {frac}")
        mism = ev.support_mismatch(nm)
        if mism:
            out.append(f"facts.objects.{nm} supports disagree with the per-frame contacts (frame, body, kind): "
                       f"{mism[:4]}")
        if ev.verified(nm):
            for k, flags in (("touch_s", ev.touch_flags(nm)), ("grasp_s", ev.grasp_flags(nm))):
                if intervals_from_flags(flags) != o[k]:
                    out.append(f"facts.objects.{nm}.{k} = {o[k]} but the per-frame contacts give "
                               f"{intervals_from_flags(flags)}")
    for j, a in f["articulations"].items():
        v = ev.art[j]
        got = {"start": v[0], "end": v[-1], "min": min(v), "max": max(v), "change": v[-1] - v[0]}
        for k, x in got.items():
            if abs(x - a[k]) > 2e-4:
                out.append(f"facts.articulations.{j}.{k} = {a[k]} but the per-frame values give {x:.6f}")
        tol, moving = f["joint_speed_tol"], flags_from_intervals(a["move_s"])
        for k in range(NFRAMES):
            sp = [abs(v[i + 1] - v[i]) / DT for i in (k - 1, k) if 0 <= i < NFRAMES - 1]
            fast = max(sp) if sp else 0.0
            if (moving[k] and fast < 0.9 * tol) or (not moving[k] and fast > 1.1 * tol):
                out.append(f"facts.articulations.{j}.move_s disagrees with the per-frame values at frame {k}")
                break
    for p in f["penetrations"]:
        if not any({a, b} == {p[1], p[2]} and abs(d - p[3]) <= 0.0015 for a, b, d in ev.contacts[p[0]]):
            out.append(f"penetration {p[:4]} is not in the per-frame contacts")
            break
    mins = [m[2] for m in ev.min_contact if m is not None]
    if (f["min_contact_dist_mm"] is None) != (not mins) or (mins and abs(min(mins) - f["min_contact_dist_mm"]) > 0.0015):
        out.append("facts.min_contact_dist_mm disagrees with min_contact_per_frame")
    return out


# ----------------------------------------------------------------------------------------------- claim evaluation
def claim_tag(c):
    t = c.get("target")
    return f"{c.get('type')}({c.get('object')}" + (f" -> {t})" if t is not None else ")") + \
        (f"[{c['limit']}]" if "limit" in c else "")


def claim_schema_problem(c, i="?"):
    if not isinstance(c, dict):
        return f"claims[{i}] is not an object"
    keys = set(c)
    if not {"type", "object", "target"} <= keys or not keys <= {"type", "object", "target", "limit"}:
        return f"claims[{i}] must have the keys type, object, target (and limit for open/close/opening/closing)"
    t = c["type"]
    if t not in CLAIM_TYPES:
        return f"claims[{i}].type = {t!r} (want one of {CLAIM_TYPES})"
    if not isinstance(c["object"], str) or not c["object"]:
        return f"claims[{i}].object must be a name"
    tg = c["target"]
    if not (tg is None or (isinstance(tg, str) and tg) or (isinstance(tg, list) and tg and len(set(tg)) == len(tg)
                                                           and all(isinstance(x, str) and x for x in tg))):
        return f"claims[{i}].target must be null, a name or a list of distinct names"
    if isinstance(tg, list) and t not in RELATION_CLAIMS:
        return f"claims[{i}]: a list target is allowed only for {RELATION_CLAIMS}"
    if t in RELATION_CLAIMS and tg is None:
        return f"claims[{i}] ({t}) needs a target"
    if t in LIMIT_CLAIMS and c.get("limit") not in ("lo", "hi"):
        return f"claims[{i}] ({t}) needs limit 'lo' or 'hi' (the joint range end that means {END_STATE[t]})"
    if t not in LIMIT_CLAIMS and "limit" in c:
        return f"claims[{i}]: limit is only for {LIMIT_CLAIMS}"
    if t == "still_at_start" and (c["object"] != "robot" or tg is not None):
        return f"claims[{i}]: still_at_start needs object 'robot' and target null"
    return None


def resolve_joint(c, arts):
    key = c["target"] if c["target"] is not None else c["object"]
    if not isinstance(key, str):
        return None, "a joint claim needs a single joint or body name"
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


def _target_z(facts, tgt, which):
    """Center height of a target at the first/last frame (free object: its position; other body: support pos)."""
    for t in (tgt if isinstance(tgt, list) else [tgt]):
        if t in facts["objects"]:
            return facts["objects"][t][f"{which}_pos_m"][2]
        pos = facts[f"{which}_support_pos_m"].get(t)
        if pos is not None:
            return pos[2]
    return None


def _in_supports(tgt, sup):
    return any(t in sup for t in (tgt if isinstance(tgt, list) else [tgt]))


def joint_limit_tol(rng, jtype):
    """Tolerance of close/open (v3.1): min(5 % of the joint range, 0.01 m for slide, 0.05 rad for hinge joints)."""
    return min(JOINT_LIMIT_FRAC * (rng[1] - rng[0]), JOINT_LIMIT_ABS[jtype])


def joint_complete(v, rng, limit, jtype):
    """(complete, near, end speed, info) for close/open (lead decision 2026-11-19): the value in the LAST frame is
    within tol of limit L, tol = joint_limit_tol (no rest window: reaching the stop counts even while still moving
    into it), and the joint was away from L by more than tol + 0.01 at some frame (it really moved to L in the clip)."""
    L = rng[0] if limit == "lo" else rng[1]
    tol = joint_limit_tol(rng, jtype)
    spd = abs(v[-1] - v[-2]) / DT  # reported only
    away = max(abs(x - L) for x in v)
    near = abs(v[-1] - L) <= tol
    info = f"end {v[-1]:+.4f}, limit {limit} = {L:+.4f} (tol {tol:.4f}), last-frame speed {spd:.4f}, largest " \
           f"distance from the limit {away:.4f}"
    return near and away > tol + JOINT_CHANGE_MIN, near, spd, info


def eval_claim(c, facts, ev):
    """{'ok': True | False, 'msg', 'review': reason or None, 'times': [event times, s]} for one schema-valid claim.
    ev: Evidence or None (then claims that need per-frame evidence fail)."""
    t, obj, tgt = c["type"], c["object"], c["target"]
    tag = claim_tag(c)
    review = REVIEW_CLAIMS.get(t)

    def res(ok, why, times=()):
        return {"ok": bool(ok), "msg": f"{tag}: {why}", "review": review if ok else None, "times": list(times),
                "start_state": t in START_STATE_CLAIMS}

    if ev is None:
        return res(False, "no per-frame evidence (ID.json) to check it against")
    objs, arts = facts["objects"], facts["articulations"]
    last = NFRAMES - 1
    w0 = ev.w0
    if t == "still_at_start":
        k = 0
        while k + 1 < NFRAMES and ev.source_index[k + 1] == ev.source_index[0]:
            k += 1
        held = (k + 1) / FPS
        ok = facts["pad_start_s"] >= STILL_AT_START_S and held >= STILL_AT_START_S - 1e-9
        return res(ok, f"pad_start_s = {facts['pad_start_s']}, held state over the first {held:.3f} s "
                       f"(need >= {STILL_AT_START_S})", [0.0])
    if t in JOINT_ONLY_CLAIMS or (t == "still" and (tgt is not None or obj not in objs)):
        j, why = resolve_joint(c, arts)
        if j is None:
            return res(False, why)
        a, v = arts[j], ev.art[j]
        unit = "rad" if a["type"] == "hinge" else "m"
        starts = [iv[0] for iv in a["move_s"]]
        if t == "still":
            span = max(v) - min(v)
            return res(span < JOINT_CHANGE_MIN, f"joint {j} max - min = {span:.4f} {unit} (need < {JOINT_CHANGE_MIN})")
        if t in ("press", "turn"):
            ch = v[-1] - v[0]
            return res(abs(ch) >= JOINT_CHANGE_MIN, f"joint {j} change = {ch:+.4f} {unit} (need |change| >= "
                                                    f"{JOINT_CHANGE_MIN})", starts)
        rng = a["range"]
        limit = c["limit"]
        if t in ("open", "close"):
            if rng is None:
                return res(False, f"joint {j} has no range, so completion cannot be measured")
            complete, near, spd, info = joint_complete(v, rng, limit, a["type"])
            return res(complete, f"joint {j} {info}" + ("" if complete else
                                                         f" -> not complete; use '{IN_PROGRESS_TYPE[t]}' wording if it is still "
                                                         f"moving toward the limit"), starts)
        # opening / closing: net change toward the limit, not complete
        sign = -1.0 if limit == "lo" else 1.0
        ch = v[-1] - v[0]
        complete = joint_complete(v, rng, limit, a["type"])[0] if rng is not None else False
        ok = sign * ch >= JOINT_CHANGE_MIN and not complete
        return res(ok, f"joint {j} net change toward {limit} = {sign * ch:+.4f} {unit} (need >= {JOINT_CHANGE_MIN}), "
                       f"complete = {complete}", starts)
    o = objs.get(obj)
    if o is None:
        return res(False, f"'{obj}' is not a free object in facts (have {sorted(objs)})")
    if o["in_view_frac"] <= 0:
        return res(False, "the object's center is outside the image in every frame (in_view_frac = 0)")
    if t not in RELATION_CLAIMS and tgt is not None:
        return res(False, f"target must be null for {t}")
    gr, tc = o["grasp_s"], o["touch_s"]
    if t == "moves":
        p = ev.pos[obj]
        k = next((k for k in range(NFRAMES) if math.dist(p[k], p[0]) * 100 >= ONSET_CM), None)
        fast = [i for i, v in enumerate(ev.speeds_cm_s(obj)) if v > REST_SPEED_CM_S]
        times = ([] if k is None else [k * DT]) + ([fast[-1] * DT] if fast else [])
        return res(o["moved_cm"] >= MOVE_CM, f"moved_cm = {o['moved_cm']} (need >= {MOVE_CM})", times)
    if t == "lift":
        z, runmin, k_on = ev.z(obj), None, None
        for k, zz in enumerate(z):
            runmin = zz if runmin is None else min(runmin, zz)
            if (zz - runmin) * 100 >= ONSET_CM:
                k_on = k
                break
        return res(o["rise_cm"] >= LIFT_CM, f"rise_cm = {o['rise_cm']} (need >= {LIFT_CM})",
                   [] if k_on is None else [k_on * DT])
    if t == "still":
        return res(o["moved_cm"] < STILL_CM, f"moved_cm = {o['moved_cm']} (need < {STILL_CM})")
    if t == "grasp":
        return res(bool(gr), f"grasp_s = {gr}", [iv[0] for iv in gr])
    if t == "touch":
        return res(bool(tc), f"touch_s = {tc}", [iv[0] for iv in tc])
    if t == "held_at_start":
        return res(bool(gr) and gr[0][0] == 0.0, f"grasp_s = {gr} (need a grasp at 0.0 s)", [0.0])
    if t == "held_at_end":
        ok = bool(gr) and abs(gr[-1][1] - LAST_FRAME_S) < 1e-6
        return res(ok, f"grasp_s = {gr} (need a grasp at {LAST_FRAME_S} s)", [gr[-1][0]] if gr else [])
    if t == "release":
        t_w = w0 * DT
        touched_w = bool(tc) and tc[-1][1] >= t_w - 1e-6
        ok = bool(gr) and gr[-1][1] < t_w - 1e-6 and not touched_w
        return res(ok, f"grasp_s = {gr}, touch_s = {tc} (need a grasp before {t_w:.3f} s and no gripper touch in the "
                       f"last {END_REST_S} s)", [gr[-1][1]] if gr else [])
    # relation claims
    if t == "on":
        sup = o["start_supports"]
        if not _in_supports(tgt, sup):
            return res(False, f"target not in start_supports = {sup}")
        tz = _target_z(facts, tgt, "start")
        if tz is None:
            return res(False, "no start position stored for the target")
        return res(o["start_pos_m"][2] > tz, f"start center z: object {o['start_pos_m'][2]:.4f} m, target {tz:.4f} m",
                   [0.0])
    sup = o["end_supports"]
    if not _in_supports(tgt, sup):
        return res(False, f"target not touched at the last frame (end_supports = {sup})")
    flags = ev.contact_flags(obj, tgt)
    attributable = flags[last]  # the per-frame contacts show the end contact that the facts show
    k = last
    while k > 0 and flags[k - 1]:
        k -= 1
    # event times: every start of a contact with the target (contacts can drop for a frame while it settles)
    times = [i * DT for i in range(NFRAMES) if flags[i] and (i == 0 or not flags[i - 1])] if attributable else \
        [LAST_FRAME_S]
    if t in ("insert", "in"):
        return res(True, f"touches the target at the last frame (end_supports = {sup})", times)
    tz = _target_z(facts, tgt, "end")
    if tz is None:
        return res(False, "no end position stored for the target")
    oz = o["end_pos_m"][2]
    if oz <= tz:
        return res(False, f"end center z: object {oz:.4f} m is not above the target {tz:.4f} m")
    if t == "lower_onto":
        drop = (max(ev.z(obj)) - ev.z(obj)[-1]) * 100
        return res(drop >= LOWER_CM, f"touches the target at the end, above it; highest center minus end height "
                                     f"{drop:.2f} cm (need >= {LOWER_CM})", times)
    # place_on
    grip_end = sorted(set(facts["gripper_bodies"]) & set(sup))
    if grip_end:
        return res(False, f"a gripper body still touches it at the last frame {grip_end}: use 'lowers ... onto' "
                          f"(and 'still holding it' if held_at_end)")
    if o["speed_end_cm_s"] >= REST_SPEED_CM_S:
        return res(False, f"end speed {o['speed_end_cm_s']} cm/s (need < {REST_SPEED_CM_S}): it is still moving; use "
                          f"'lowers ... onto'")
    if attributable:
        n_on = sum(flags[w0:])
        if n_on < NFRAMES - w0:
            return res(False, f"touches the target in only {n_on} of the last {NFRAMES - w0} frames (contact since "
                              f"{k * DT:.3f} s; need the whole last {END_REST_S} s): use 'lowers ... onto'", times)
        return res(True, f"rests on the target: contact since {k * DT:.3f} s, end speed {o['speed_end_cm_s']} cm/s, "
                         f"no gripper contact", times)
    z = ev.z(obj)[w0:]
    dz, vmax = (max(z) - min(z)) * 1000, max(ev.speeds_cm_s(obj, w0))
    ok = dz <= REST_DZ_MM and vmax < REST_SPEED_CM_S
    return res(ok, f"contacts with the target cannot be attributed per frame; over the last {END_REST_S} s height "
                   f"range {dz:.2f} mm (need <= {REST_DZ_MM}) and max speed {vmax:.2f} cm/s (need < "
                   f"{REST_SPEED_CM_S})", times)


# ----------------------------------------------------------------------------------------------- variant conditions
COND_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def condition_schema_problem(cd, i):
    if not isinstance(cd, dict):
        return f"variant_conditions[{i}] is not an object"
    if cd.get("type") == "fact":
        if set(cd) != {"type", "path", "op", "value"} or not isinstance(cd["path"], str) or cd["op"] not in COND_OPS:
            return f"variant_conditions[{i}]: a fact condition is {{type: 'fact', path: 'a.b.c', op: one of " \
                   f"{sorted(COND_OPS)}, value}}"
        if cd["op"] not in ("==", "!=") and not is_num(cd["value"]):
            return f"variant_conditions[{i}]: op {cd['op']} needs a number"
        return None
    if not isinstance(cd.get("expect"), bool):
        return f"variant_conditions[{i}]: a claim condition is a claim plus expect: true | false"
    return claim_schema_problem({k: v for k, v in cd.items() if k != "expect"}, f"variant_conditions {i}")


def fact_at(facts, path):
    cur = facts
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and re.fullmatch(r"-?\d+", part) and -len(cur) <= int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError(path)
    return cur


def eval_conditions(conds, facts, ev):
    """(all hold, [messages]) of schema-valid variant conditions."""
    ok, msgs = True, []
    for i, cd in enumerate(conds):
        if cd["type"] == "fact":
            try:
                v = fact_at(facts, cd["path"])
                good = COND_OPS[cd["op"]](v, cd["value"])
            except (KeyError, TypeError):
                v, good = "missing", False
            msgs.append(f"condition {i}: facts.{cd['path']} = {v} {cd['op']} {cd['value']}: {good}")
        else:
            r = eval_claim({k: x for k, x in cd.items() if k != "expect"}, facts, ev)
            good = r["ok"] == cd["expect"]
            msgs.append(f"condition {i}: {r['msg']} -> {r['ok']} (expect {cd['expect']})")
        ok = ok and good
    return ok, msgs


# ----------------------------------------------------------------------------------------------- text scan (H1)
HOLD = {"grasp", "held_at_start", "held_at_end"}
PLACE = {"place_on", "insert", "in"}
JOINTS_ALL = {"open", "close", "opening", "closing", "turn"}
VERBS = [  # (item = lemma, forms, claim types that cover it)
    ("lift", "lift lifts lifting lifted", {"lift"}),
    ("raise", "raise raises raising raised", {"lift"}),
    ("rise", "rise rises rising rose risen", {"lift"}),
    ("pick up", "pick picks picking picked", {"lift"}),
    ("grasp", "grasp grasps grasping grasped", HOLD),
    ("grab", "grab grabs grabbing grabbed", HOLD),
    ("grip", "grip grips gripping gripped", HOLD),
    ("hold", "hold holds holding held", HOLD),
    ("catch", "catch catches catching caught", HOLD),
    ("keep", "keep keeps keeping kept", {"held_at_end", "still"}),
    ("carry", "carry carries carrying carried", {"moves"}),
    ("bring", "bring brings bringing brought", {"moves"}),
    ("take", "take takes taking took taken", {"grasp", "moves"}),
    ("move", "move moves moving moved", {"moves"}),
    ("slide", "slide slides sliding slid", {"moves"}),
    ("roll", "roll rolls rolling rolled", {"moves"}),
    ("fall", "fall falls falling fell fallen", {"moves"}),
    ("push", "push pushes pushing pushed", {"moves", "press"} | JOINTS_ALL),
    ("pull", "pull pulls pulling pulled", {"moves"} | JOINTS_ALL),
    ("place", "place places placing placed", PLACE),
    ("put", "put puts putting", PLACE),
    ("set", "set sets setting", PLACE),
    ("stack", "stack stacks stacking stacked", {"place_on"}),
    ("lower", "lower lowers lowering lowered", {"lower_onto", "place_on", "insert", "in"}),
    ("land", "land lands landing landed", {"lower_onto", "place_on"}),
    ("insert", "insert inserts inserting inserted", {"insert", "in"}),
    ("fit", "fit fits fitting fitted", {"insert", "in"}),
    ("thread", "thread threads threading threaded", {"insert"}),
    ("release", "release releases releasing released", {"release"}),
    ("drop", "drop drops dropping dropped", {"release"}),
    ("open", "open opens opening opened", {"open"}),
    ("close", "close closes closing closed shut shuts shutting", {"close"}),
    ("press", "press presses pressing pressed", {"press"}),
    ("turn", "turn turns turning turned", {"turn"}),
    ("rotate", "rotate rotates rotating rotated", {"turn"}),
    ("twist", "twist twists twisting twisted", {"turn"}),
    ("swing", "swing swings swinging swung", JOINTS_ALL),
    ("touch", "touch touches touching touched", {"touch", "grasp"}),
    ("stay", "stay stays staying stayed", {"still"}),
    ("remain", "remain remains remaining remained", {"still"}),
    ("rest", "rest rests resting rested", {"on", "still", "place_on"}),
    ("sit", "sit sits sitting sat", {"on", "still", "place_on"}),
    ("lie", "lie lies lying lay", {"on", "still", "place_on"}),
    ("stand", "stand stands standing stood", {"on", "still"}),
    ("reach", "reach reaches reaching reached", set()),
    ("approach", "approach approaches approaching approached", set()),
    ("return", "return returns returning returned", set()),
    ("retreat", "retreat retreats retreating retreated", set()),
    ("withdraw", "withdraw withdraws withdrawing withdrew withdrawn", set()),
    ("go", "go goes going went gone", set()),
    ("come", "come comes coming came", set()),
    ("descend", "descend descends descending descended", set()),
    ("pass", "pass passes passing passed", set()),
    ("leave", "leave leaves leaving", set()),
    ("work", "work works working worked", set()),
    ("mount", "mount mounts mounting mounted", set()),
    ("separate", "separate separates separating separated", set()),
    ("join", "join joins joining joined", set()),
    ("meet", "meet meets meeting met", set()),
    ("hit", "hit hits hitting", set()),
    ("collide", "collide collides colliding collided", set()),
    ("bump", "bump bumps bumping bumped", set()),
    ("slip", "slip slips slipping slipped", set()),
    ("bounce", "bounce bounces bouncing bounced", set()),
    ("pour", "pour pours pouring poured", set()),
    ("tilt", "tilt tilts tilting tilted", set()),
    ("flip", "flip flips flipping flipped", set()),
    ("tip", "tip tips tipping tipped", set()),
    ("topple", "topple topples toppling toppled", set()),
    ("knock", "knock knocks knocking knocked", set()),
    ("throw", "throw throws throwing threw thrown", set()),
    ("toss", "toss tosses tossing tossed", set()),
    ("hang", "hang hangs hanging hung", set()),
    ("wipe", "wipe wipes wiping wiped", set()),
    ("fold", "fold folds folding folded", set()),
    ("stir", "stir stirs stirring stirred", set()),
    ("scoop", "scoop scoops scooping scooped", set()),
    ("shake", "shake shakes shaking shook shaken", set()),
    ("drag", "drag drags dragging dragged", set()),
    ("lean", "lean leans leaning leaned", set()),
]
FORM_TO_VERB = {}
for _lemma, _forms, _cov in VERBS:
    for _f in _forms.split():
        FORM_TO_VERB.setdefault(_f, (_lemma, frozenset(_cov)))
RELATION_ITEMS = {
    "appearance": "colour, material, size or shape words",
    "camera_view": "camera position or viewing direction",
    "direction": "horizontal direction or position: left, right, front, back, behind, toward, away, middle, ...",
    "vertical": "vertical position: above, below, over, under, top, bottom, up, down",
    "scene_layout": "static placement: next to, beside, near, around, inside, between, along, ...",
    "order": "order or timing words other than a measured 'then': after, before, first, finally, while, when, ...",
    "actor": "which arm or gripper acts: left arm, right gripper, both arms, ...",
    "robot_motion": "a motion of the robot itself (an arm or gripper that moves, opens, closes, lowers, reaches, ...)",
    "handover": "one arm hands an object over to the other (hand ... over, handover, transfer)",
    "open_state": "an object or gripper described as open or closed: 'the open drawer', 'its open gripper'",
    "initial_state": "'already' + a state that no claim measures",
    "insertion": "'through' (threading, passing through a ring or hole)",
    "still": "'still' as a state (stays still)",
    "still_at_start": "'still at first' (claim still_at_start)",
    "held_at_start": "'already holds' (claim held_at_start)",
    "held_at_end": "'still holding' (claim held_at_end)",
}
KNOWN_ITEMS = set(RELATION_ITEMS) | {lemma for lemma, _, _ in VERBS} | {"let go"}
WORDS = {
    "appearance": """white black gray grey red green blue yellow orange purple pink brown beige golden gold silver
        dark light pale bright wooden wood metal metallic plastic glass ceramic porcelain rubber cardboard paper steel
        striped patterned plain shiny transparent colored coloured small smaller smallest large larger largest big
        bigger biggest little tiny tall taller short shorter long longer thin thinner thick wide narrow round square
        flat rectangular cylindrical cubic spherical empty full""",
    "camera_view": "camera cameras view views viewed viewpoint seen looking looks look facing faces fixed",
    "direction": """left right leftward leftwards rightward rightwards front back behind rear forward forwards
        backward backwards toward towards away sideways across middle center centre central opposite diagonal
        diagonally far farther further closer apart together aside ahead outward inward clockwise counterclockwise
        anticlockwise side sides""",
    "vertical": """above below under underneath beneath over top bottom up down upward upwards downward downwards
        high higher highest overhead upright vertical vertically""",
    "scene_layout": "beside nearby near around inside outside within among against along alongside adjacent between",
    "order": "after afterwards afterward before first firstly finally later while when until once meanwhile again "
             "initially eventually soon",
}
WORD_ITEM = {w: item for item, ws in WORDS.items() for w in ws.split()}
ROBOT_PARTS = set("arm arms gripper grippers finger fingers robot robots wrist jaw jaws claw claws".split())
ACTOR_QUAL = set("left right both two each other one second".split())
DETERMINERS = set("the a an its their his her this that these those both each every one two".split())
MOTION_VERBS = {"move", "lower", "raise", "lift", "open", "close", "turn", "push", "pull", "swing", "reach",
                "approach", "return", "retreat", "withdraw", "go", "come", "descend", "rise", "slide", "rotate"}
OBJ_SKIP = DETERMINERS | set("open closed empty own".split()) | set(WORDS["appearance"].split())
SUBJ_SKIP = set("then also slowly quickly now first again finally gently".split())
INTRANSITIVE_NEXT = set("""back away up down to toward towards forward forwards backward backwards over above around
    in out off apart together left right aside again slightly slowly quickly and then while into onto from near
    closer close inward outward upward downward , . ; :""".split())
IN_PROGRESS = set("almost nearly partly partially halfway mostly half".split())
FUNCTION_WORDS = set("""the a an this that these those it its them they their his her him my our your to toward
    towards into onto on in at by with from of off up down out over under through and or but then while again fully
    slowly quickly gently halfway partly partially completely slightly wide all both each every one two three some
    until so as back away is was are were be been""".split())


def tokenize(text):
    return re.findall(r"[a-z]+|[^\sa-z]", text.lower())


def scan_prompt(prompt, claims=()):
    """Scan the full prompt. Returns a list of detections {item, form, pos, covered_by (claim types), kind}; kind is
    'verb', 'relation' or 'then'. A detection is covered if the line has a claim of a type in covered_by (empty:
    never). Use scan_report(prompt, claims) for the items that must be listed in `unmeasured`."""
    toks = tokenize(prompt)
    n = len(toks)
    out = []
    skip = set()

    def add(item, i, form, cov=frozenset(), kind="relation"):
        out.append({"item": item, "form": form, "pos": i, "covered_by": sorted(cov), "kind": kind})

    for i, tok in enumerate(toks):
        if i in skip:
            continue
        prev = toks[i - 1] if i > 0 else ""
        prev2 = toks[i - 2] if i > 1 else ""
        nxt = toks[i + 1] if i + 1 < n else ""
        # --- fixed phrases first
        if tok in ("let", "lets", "letting") and nxt == "go":
            add("let go", i, f"{tok} go", {"release"}, "verb")
            skip.add(i + 1)
            continue
        if tok in ("hand", "hands", "handed", "handing") and "over" in toks[i + 1:i + 6]:
            add("handover", i, " ".join(toks[i:i + 1 + toks[i + 1:i + 6].index("over") + 1]))
            skip.add(i + 1 + toks[i + 1:i + 6].index("over"))
            continue
        if tok in ("handover", "transfer", "transfers", "transferring", "transferred"):
            add("handover", i, tok)
            continue
        if tok == "still":
            if nxt == "at" and i + 2 < n and toks[i + 2] == "first":
                add("still_at_start", i, "still at first", {"still_at_start"}, "verb")
                skip.update({i + 1, i + 2})
                continue
            window = toks[i + 1:i + 3]
            if any(FORM_TO_VERB.get(w, ("",))[0] in ("hold", "grasp", "grip", "keep") for w in window):
                add("held_at_end", i, "still " + " ".join(window), {"held_at_end"}, "verb")
                skip.update(i + 1 + k for k, w in enumerate(window) if w in FORM_TO_VERB)
                continue
            add("still", i, "still", {"still", "still_at_start"})
            continue
        if tok == "already":
            window = toks[i + 1:i + 3]
            lem = [FORM_TO_VERB[w][0] for w in window if w in FORM_TO_VERB]
            if any(x in ("hold", "grasp", "grip") for x in lem):
                add("held_at_start", i, "already " + " ".join(window), {"held_at_start"}, "verb")
                skip.update(i + 1 + k for k, w in enumerate(window) if w in FORM_TO_VERB)
            elif any(x in ("sit", "rest", "lie", "stand") for x in lem):
                add("initial_state", i, "already " + " ".join(window), {"on"}, "verb")
                skip.update(i + 1 + k for k, w in enumerate(window) if w in FORM_TO_VERB)
            else:
                add("initial_state", i, "already")
            continue
        if tok == "then":
            add("order", i, "then", kind="then")
            continue
        if tok == "next" and nxt == "to":
            add("scene_layout", i, "next to")
            continue
        if tok == "next":
            add("order", i, "next")
            continue
        if tok == "close" and nxt == "to":
            add("direction", i, "close to")
            skip.add(i + 1)
            continue
        if tok == "at" and nxt == "first":
            add("order", i, "at first")
            skip.add(i + 1)
            continue
        # --- actor: left/right/both/two ... arm/gripper (up to two words between)
        if tok in ROBOT_PARTS and tok not in ("robot", "robots"):
            back = [w for w in toks[max(0, i - 3):i] if w.isalpha()]
            if any(w in ACTOR_QUAL for w in back):
                add("actor", i, " ".join(back + [tok]))
        # --- verbs
        if tok in FORM_TO_VERB:
            lemma, cov = FORM_TO_VERB[tok]
            if lemma in ("open", "close") and prev in DETERMINERS and tok in ("open", "opened", "closed", "shut") \
                    and nxt.isalpha() and nxt not in FUNCTION_WORDS:
                add("open_state", i, f"{prev} {tok} {nxt}")
                continue
            if lemma == "pick up" and nxt == "up":
                skip.add(i + 1)
            in_progress = prev in IN_PROGRESS or (prev == "to" and prev2 in (
                "start", "starts", "starting", "begin", "begins", "beginning")) or \
                (tok.endswith("ing") and prev in ("is", "are", "keeps"))
            if lemma in ("open", "close") and in_progress:
                cov = frozenset({IN_PROGRESS_TYPE[lemma]})
            if lemma in MOTION_VERBS:
                j = i + 1
                while j < n and j < i + 5 and toks[j] in OBJ_SKIP:
                    j += 1
                obj_robot = j < n and toks[j] in ROBOT_PARTS
                k = i - 1
                while k >= 0 and k > i - 3 and toks[k] in SUBJ_SKIP:
                    k -= 1
                subj_robot = k >= 0 and toks[k] in ROBOT_PARTS
                intransitive = nxt == "" or nxt in INTRANSITIVE_NEXT
                if obj_robot or (subj_robot and intransitive):
                    add("robot_motion", i, f"{prev} {tok} {nxt}".strip(), kind="verb")
                    continue
            add(lemma, i, (prev + " " + tok) if in_progress else tok, cov, "verb")
            continue
        item = WORD_ITEM.get(tok)
        if item:
            if item == "vertical" and tok == "up" and prev in ("pick", "picks", "picking", "picked"):
                continue
            add(item, i, tok)
        elif tok == "through":
            add("insertion", i, tok)
    return out


def unmeasured_items(unmeasured):
    """Item names of an `unmeasured` list: each entry is 'item' or 'item: free text'."""
    return [u.split(":", 1)[0].strip() for u in unmeasured]


def scan_report(prompt, claims):
    """Detections of scan_prompt with coverage: {'detections': [...], 'uncovered_items': sorted item names that must
    be listed in `unmeasured` (a 'then' is assumed measurable here; check_line decides)}."""
    types = {c.get("type") for c in claims if isinstance(c, dict)}
    dets = scan_prompt(prompt, claims)
    for d in dets:
        d["covered"] = bool(set(d["covered_by"]) & types)
    return {"detections": dets, "uncovered_items": sorted({d["item"] for d in dets
                                                            if not d["covered"] and d["kind"] != "then"})}


def order_check(dets, claim_results):
    """'X ..., then Y': for every measured verb a before and b after the 'then' (between neighbouring 'then's), b's
    latest event time must be >= a's earliest event time - ORDER_TOL_S. Returns ([problems], [unmeasured then
    positions])."""
    timed = []  # (pos, form, earliest, latest, latest without start states or None)
    for d in dets:
        if d["kind"] != "verb" or not d["covered_by"]:
            continue
        # event times of matching claims, also of claims that fail their endpoint test (the event itself happened)
        match = [(t, r["start_state"]) for c, r in claim_results if c["type"] in d["covered_by"] for t in r["times"]]
        if match:
            events = [t for t, st in match if not st]
            timed.append((d["pos"], d["form"], min(t for t, _ in match), max(t for t, _ in match),
                          max(events) if events else None))
    thens = [d["pos"] for d in dets if d["kind"] == "then"]
    problems, unmeasured = [], []
    for idx, p in enumerate(thens):
        lo = thens[idx - 1] if idx > 0 else -1
        hi = thens[idx + 1] if idx + 1 < len(thens) else 10 ** 9
        before = [x for x in timed if lo < x[0] < p]
        after = [(pos, form, a, b, b) for pos, form, a, _, b in timed if p < pos < hi and b is not None]
        if not before or not after:
            unmeasured.append(p)
            continue
        for a in before:
            for b in after:
                if b[3] < a[2] - ORDER_TOL_S:
                    problems.append(f"order: '{a[1]}' comes before 'then' but its event starts at {a[2]:.3f} s, after "
                                    f"'{b[1]}' (latest event {b[3]:.3f} s)")
    return problems, unmeasured


# ----------------------------------------------------------------------------------------------- one line
FIELD_TYPES = {
    "schema_version": "int", "id": "str", "video": "str", "source": "str", "task": "str", "episode_key": "str",
    "split": "str", "camera": "str", "clip_start_s": "num_or_null", "evidence_type": "str", "facts": "dict_or_null",
    "scene_text": "str", "action_text": "str", "prompt": "str", "claims": "list", "prompt_made_by": "str",
    "sidecar_sha1": "str_or_null", "video_sha1": "str", "template_id": "str", "template_variant": "str",
    "variant_conditions": "list", "unmeasured": "list",
}
TYPE_OK = {"int": is_int, "str": lambda v: isinstance(v, str), "num_or_null": lambda v: v is None or is_num(v),
           "dict_or_null": lambda v: v is None or isinstance(v, dict), "list": lambda v: isinstance(v, list),
           "str_or_null": lambda v: v is None or isinstance(v, str)}


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def canon_claims(claims):
    return canon(sorted(canon(c) for c in claims))


def check_line(line, meta=None, max_penetration_mm=MAX_PENETRATION_MM):
    """All checks of one manifest line that need no video decoding. meta: the loaded ID.json (needed for sim_state).
    Returns {problems, review_needs, notes, detections, conditions_ok, conditions, claim_results, schema_ok}."""
    r = {"problems": [], "review_needs": [], "notes": [], "detections": [], "conditions_ok": None, "conditions": [],
         "claim_results": [], "schema_ok": False, "uncovered_items": []}
    P = r["problems"]
    if not isinstance(line, dict):
        P.append("entry is not a JSON object")
        return r
    for k, kind in FIELD_TYPES.items():
        if k not in line:
            P.append(f"missing field {k}")
        elif not TYPE_OK[kind](line[k]):
            P.append(f"field {k} has the wrong type ({type(line[k]).__name__})")
    if P:
        return r
    r["schema_ok"] = True
    if line["schema_version"] != MANIFEST_SCHEMA:
        P.append(f"schema_version = {line['schema_version']} (want {MANIFEST_SCHEMA}: add template_id, "
                 f"template_variant, variant_conditions, unmeasured and v3 claims)")
    for k in ("id", "source", "task", "episode_key", "camera", "prompt_made_by", "video", "template_id",
              "template_variant"):
        if not is_str(line[k]):
            P.append(f"field {k} is empty or has outer whitespace")
    if line["split"] not in SPLITS:
        P.append(f"split = {line['split']!r} (want one of {SPLITS})")
    for k in ("scene_text", "action_text", "prompt"):
        P += text_problems(k, line[k])
    if line["prompt"] != line["scene_text"] + " " + line["action_text"]:
        P.append("prompt != scene_text + ' ' + action_text")
    if not SHA1.match(line["video_sha1"]):
        P.append("video_sha1 is not a 40-digit hex sha1")
    vr = line.get("visual_review")
    if isinstance(vr, dict) and vr.get("result") == "fail":
        P.append(f"visual_review (v2 field) says fail: {vr.get('note')}")
    elif vr is not None:
        r["notes"].append("visual_review (v2 field) is ignored by v3: write a review record in reviews.jsonl")
    if line.get("template_expected") is False or line.get("template_notes"):
        r["review_needs"].append(f"template warning {line.get('template_notes')}: needs a CLIP review")
    # unmeasured
    um = line["unmeasured"]
    if not all(isinstance(u, str) and u.strip() for u in um):
        P.append("unmeasured must be a list of non-empty strings ('item' or 'item: free text')")
        um = []
    items = unmeasured_items(um)
    bad = sorted(set(items) - KNOWN_ITEMS)
    if bad:
        P.append(f"unknown unmeasured items {bad} (known: the relation items {sorted(RELATION_ITEMS)} and verb "
                 f"lemmas such as 'reach', 'hand over' -> 'handover')")
    # claims and conditions schema
    claims, claims_ok = line["claims"], True
    for i, c in enumerate(claims):
        why = claim_schema_problem(c, i)
        if why:
            P.append(why)
            claims_ok = False
    if claims_ok and len({canon(c) for c in claims}) != len(claims):
        P.append("claims contain duplicates")
    conds = line["variant_conditions"]
    cond_ok = True
    for i, cd in enumerate(conds):
        why = condition_schema_problem(cd, i)
        if why:
            P.append(why)
            cond_ok = False
    ev = line["evidence_type"]
    if ev not in EVIDENCE_TYPES:
        P.append(f"evidence_type = {ev!r} (want one of {EVIDENCE_TYPES})")
        return r
    # text scan
    dets = scan_prompt(line["prompt"]) if isinstance(line["prompt"], str) else []
    r["detections"] = dets
    types = {c["type"] for c in claims} if claims_ok else set()
    if ev == "no_state":
        if line["facts"] is not None:
            P.append("no_state entries must have facts: null")
        if claims:
            P.append("no_state entries must have claims: [] (there are no facts to check them against)")
        if conds:
            P.append("no_state entries must have variant_conditions: [] (nothing to evaluate)")
        r["review_needs"].append("evidence_type no_state: needs a CLIP review")
        r["uncovered_items"] = sorted({d["item"] for d in dets})
        missing = sorted({d["item"] for d in dets} - set(items))
        if missing:
            P.append(f"statements not listed in unmeasured: {missing} (a no_state clip has no claims)")
        if um:
            r["review_needs"].append(f"unmeasured items {sorted(set(items))}")
        return r
    # sim_state
    if line["clip_start_s"] is None:
        P.append("clip_start_s must be a number for sim_state")
    if line["sidecar_sha1"] is None or not SHA1.match(line["sidecar_sha1"]):
        P.append("sidecar_sha1 must be a 40-digit hex sha1 for sim_state")
    facts = line["facts"]
    if facts is None:
        P.append("facts missing (null) for sim_state")
        return r
    fp = facts_problems(facts)
    if fp:
        P += fp
        return r
    evid = None
    if meta is not None:
        ep = evidence_problems(meta, facts) if isinstance(meta, dict) else ["ID.json is not a JSON object"]
        if ep:
            P += ep
        else:
            evid = Evidence(meta, facts)
            P += recompute_problems(evid)
    else:
        P.append("ID.json not available: claims cannot be checked against the per-frame evidence")
    if claims_ok:
        for c in claims:
            res = eval_claim(c, facts, evid)
            r["claim_results"].append((c, res))
            if not res["ok"]:
                P.append(res["msg"])
            elif res["review"]:
                r["review_needs"].append(f"{res['msg']} [review: {res['review']}]")
            else:
                r["notes"].append(res["msg"])
    if cond_ok and evid is not None:
        r["conditions_ok"], r["conditions"] = eval_conditions(conds, facts, evid)
    # text coverage
    order_probs, order_unmeasured = order_check(dets, r["claim_results"]) if claims_ok else ([], [])
    P += order_probs
    uncovered = set()
    for d in dets:
        if d["kind"] == "then":
            d["covered"] = d["pos"] not in order_unmeasured
        else:
            d["covered"] = bool(set(d["covered_by"]) & types)
        if not d["covered"]:
            uncovered.add(d["item"])
    r["uncovered_items"] = sorted(uncovered)
    missing = sorted(uncovered - set(items))
    if missing:
        forms = {m: sorted({d["form"] for d in dets if d["item"] == m and not d["covered"]}) for m in missing}
        P.append(f"statements neither covered by a claim nor listed in unmeasured: {forms}")
    extra = sorted(set(items) - {d["item"] for d in dets})
    if extra:
        r["notes"].append(f"unmeasured items not found in the prompt: {extra}")
    if um:
        r["review_needs"].append(f"unmeasured items {sorted(set(items))}")
    # penetration (v2 rule)
    hidden = {nm for nm, o in facts["objects"].items() if o["in_view_frac"] <= 0}
    counted = [p for p in facts["penetrations"] if p[4] not in hidden and p[5] not in hidden]
    if sorted({p[0] for p in counted}) != sorted(facts["penetration_frames"]):
        P.append("facts.penetration_frames does not match facts.penetrations")
    if counted:
        deepest = min(counted, key=lambda p: p[3])
        msg = f"deepest {deepest[3]} mm between {deepest[1]} and {deepest[2]} at frame {deepest[0]}"
        if deepest[3] < -max_penetration_mm:
            P.append(f"penetration deeper than {max_penetration_mm} mm: {msg}")
        else:
            r["notes"].append(f"penetration within {max_penetration_mm} mm: {msg}")
    return r


# ----------------------------------------------------------------------------------------------- video, PNG, files
def ffmpeg_exe(path=None):
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("no ffmpeg: pass --ffmpeg PATH or install imageio-ffmpeg")
        return exe


def ffmpeg_version(exe):
    try:
        r = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
        return r.stdout.splitlines()[0] if r.stdout else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def input_block(stderr):
    """Lines of the 'Input #0' block of an ffmpeg banner: the 'Input #0' line and the indented lines after it. The
    block ends at the first line that is not indented ('Output #0', 'Stream mapping:', '[out#0 ...', 'size=').
    FFmpeg 6.1 prints 'Output #0' BEFORE 'Stream mapping:', FFmpeg 7/9 after it (audit M3)."""
    lines, out, inside = stderr.splitlines(), [], False
    for ln in lines:
        if ln.startswith("Input #0"):
            inside = True
            out.append(ln)
        elif inside:
            if ln[:1] in (" ", "\t"):
                out.append(ln)
            else:
                break
    return "\n".join(out)


def parse_banner(stderr):
    """(container, [(stream kind, description)]) from the Input #0 block only."""
    head = input_block(stderr)
    m = re.search(r"Input #0, ([^ ]+), from", head)
    container = m.group(1).rstrip(",") if m else None
    streams = re.findall(r"Stream #0:\d+[^:]*: (\w+): ([^\n]*)", head)
    return container, streams


def probe_video(path, ffmpeg=None, want=FORMAT):
    exe = ffmpeg_exe(ffmpeg)
    props, problems = {}, []
    r1 = subprocess.run([exe, "-hide_banner", "-nostdin", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "framemd5",
                         "-"], capture_output=True, text=True, timeout=300)
    if r1.returncode != 0:
        tail = r1.stderr.strip().splitlines()[-1:] or [""]
        return props, [f"ffmpeg could not read the packets (exit {r1.returncode}): {tail[0]}"]
    container, streams = parse_banner(r1.stderr)
    props["container"] = container
    if not container or "mp4" not in container.split(","):
        problems.append(f"container {container} (want mp4)")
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


def decode_rgb(exe, path):
    """First image of a video or image file as 8-bit RGB bytes (ffmpeg, rawvideo rgb24)."""
    r = subprocess.run([exe, "-hide_banner", "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, timeout=120)
    if r.returncode != 0:
        raise ValueError(r.stderr.decode(errors="replace").strip()[:200])
    return r.stdout


def png_problems(video, png, ffmpeg=None):
    """ID_first.png must equal frame 0 decoded from the MP4 (PNG_DOC). Returns (problems, info)."""
    exe = ffmpeg_exe(ffmpeg)
    want = FORMAT["width"] * FORMAT["height"] * 3
    try:
        a, b = decode_rgb(exe, video), decode_rgb(exe, png)
    except (ValueError, subprocess.SubprocessError, OSError) as e:
        return [f"ID_first.png or frame 0 cannot be decoded: {e}"], {}
    if len(b) != want or len(a) != want:
        return [f"ID_first.png has {len(b)} RGB bytes, frame 0 has {len(a)} (want {want} = 832x480x3)"], {}
    try:
        import numpy as np
        d = np.abs(np.frombuffer(a, np.uint8).astype(np.int16) - np.frombuffer(b, np.uint8).astype(np.int16))
        mean, big = float(d.mean()), float((d > PNG_BIG_LEVELS).mean())
    except ImportError:
        diffs = [abs(x - y) for x, y in zip(a, b)]
        mean, big = sum(diffs) / want, sum(1 for x in diffs if x > PNG_BIG_LEVELS) / want
    info = {"png_mean_abs_diff": round(mean, 4), "png_frac_over_2_levels": round(big, 6), "png_sha1": sha1_file(png)}
    if mean >= PNG_MEAN_TOL or big > PNG_BIG_FRAC:
        return [f"ID_first.png differs from decoded frame 0: mean |diff| {mean:.3f} levels (need < {PNG_MEAN_TOL}), "
                f"{100 * big:.3f} % of values differ by > {PNG_BIG_LEVELS} levels (need <= {100 * PNG_BIG_FRAC} %)"], info
    return [], info


def resolve_inside(root_real, rel):
    if os.path.isabs(rel) or rel != os.path.normpath(rel) or rel.startswith("..") or "\\" in rel:
        return None, f"path {rel!r} must be a normalized relative path"
    p = os.path.realpath(os.path.join(root_real, rel))
    if os.path.commonpath([root_real, p]) != root_real:
        return None, f"path {rel!r} resolves outside the dataset root"
    return p, None


def sidecar_identity_problems(meta, line):
    if not isinstance(meta, dict):
        return ["ID.json is not a JSON object"]
    if meta.get("schema_version") != SIDECAR_SCHEMA:
        return [f"ID.json schema_version = {meta.get('schema_version')} (want {SIDECAR_SCHEMA}, simclip v2)"]
    out = []
    v = meta.get("video")
    if not isinstance(v, dict):
        return ["ID.json video record missing"]
    if meta.get("id") != line["id"]:
        out.append(f"ID.json id {meta.get('id')!r} != manifest id")
    if v.get("camera") != line["camera"]:
        out.append(f"ID.json camera {v.get('camera')!r} != manifest camera {line['camera']!r}")
    fps_ok = is_num(v.get("fps")) and Fraction(v["fps"]) == FORMAT["fps"]  # exact (audit: no limit_denominator)
    if v.get("frames") != FORMAT["frames"] or not fps_ok or (v.get("width"), v.get("height")) != (
            FORMAT["width"], FORMAT["height"]):
        out.append(f"ID.json video {v.get('frames')} frames at {v.get('fps')} fps, {v.get('width')}x{v.get('height')} "
                   f"(want 121 at exactly 24, 832x480)")
    if line["evidence_type"] == "sim_state":
        cs = (meta.get("episode") or {}).get("clip_start_s")
        if not is_num(cs) or line["clip_start_s"] is None or abs(cs - line["clip_start_s"]) > 5e-4:
            out.append(f"ID.json clip_start_s {cs} != manifest {line['clip_start_s']}")
        if line["facts"] != meta.get("facts"):
            out.append("facts differ from ID.json")
    elif meta.get("facts") is not None:
        out.append("no_state entry but ID.json has facts")
    return out


def file_checks(root_real, line, ffmpeg=None, check_format=True):
    """(problems, format props, loaded ID.json or None, png info). Assumes the line passed the type checks."""
    out, meta, png_info = [], None, {}
    video, why = resolve_inside(root_real, line["video"])
    if why:
        return [why], {}, None, {}
    if not os.path.isfile(video):
        return [f"video {line['video']} not found"], {}, None, {}
    if not video.endswith(".mp4"):
        out.append("video file must end with .mp4")
    stem = video[:-4]
    if sha1_file(video) != line["video_sha1"]:
        out.append("video_sha1 does not match the video file")
    sidecar = stem + ".json"
    if not os.path.isfile(sidecar):
        out.append("missing ID.json next to the video")
    else:
        if line["sidecar_sha1"] is not None and sha1_file(sidecar) != line["sidecar_sha1"]:
            out.append("sidecar_sha1 does not match ID.json")
        if line["evidence_type"] == "sim_state" and line["sidecar_sha1"] is None:
            out.append("sim_state entry without sidecar_sha1")
        try:
            with open(sidecar) as fh:
                meta = json.load(fh)
            out += sidecar_identity_problems(meta, line)
        except ValueError as e:
            out.append(f"ID.json unreadable: {e}")
            meta = None
    png = stem + "_first.png"
    props = {}
    if not os.path.isfile(png):
        out.append("missing ID_first.png next to the video")
    elif check_format:
        pp, png_info = png_problems(video, png, ffmpeg)
        out += pp
    if check_format:
        props, fp = probe_video(video, ffmpeg)
        out += fp
    return out, props, meta, png_info


# ----------------------------------------------------------------------------------------------- reviews
REVIEW_DOC = """
reviews.jsonl (next to the manifests, or --reviews), one JSON object per line:
  template review {"scope": "template", "template_id", "template_variant", "camera_family": "<camera>" | "all",
                   "reviewed_clip_ids": [>= 5 distinct ids], "reviewer", "verdict": "pass" | "fail", "note",
                   "date": "YYYY-MM-DD"}
  clip review     {"scope": "clip", "id", "prompt_sha1", "video_sha1", "reviewer", "verdict", "note"[, "date"]}
A clip review covers its clip only if prompt_sha1 == sha1(prompt, UTF-8) and video_sha1 equal the current values.
A template review is valid only if its reviewed clips exist, have this template_id/variant (and camera, unless
"all"), pass every hard check, satisfy their variant conditions, agree on claims, unmeasured items and conditions,
and (camera_family "all") include every camera that the variant has in the manifests. It covers a clip only if
template_id/variant (and camera) match, the clip's prompt is the prompt of one of the reviewed clips, its claims,
unmeasured items and variant_conditions equal theirs, its conditions hold, and it is sim_state without template
warnings (no_state clips and template warnings need clip reviews). A covering review with verdict "fail" fails the
clip.
"""
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def review_record_problem(rec):
    if not isinstance(rec, dict):
        return "review record is not a JSON object"
    for k in ("reviewer", "note"):
        if not is_str(rec.get(k)):
            return f"review record: {k} must be a non-empty string"
    if rec.get("verdict") not in ("pass", "fail"):
        return "review record: verdict must be 'pass' or 'fail'"
    scope = rec.get("scope")
    if scope == "clip":
        if not is_str(rec.get("id")):
            return "clip review: id missing"
        for k in ("prompt_sha1", "video_sha1"):
            if not (isinstance(rec.get(k), str) and SHA1.match(rec[k])):
                return f"clip review: {k} must be a 40-digit hex sha1"
        return None
    if scope == "template":
        for k in ("template_id", "template_variant", "camera_family"):
            if not is_str(rec.get(k)):
                return f"template review: {k} missing"
        ids = rec.get("reviewed_clip_ids")
        if not (isinstance(ids, list) and all(is_str(x) for x in ids) and len(set(ids)) == len(ids)):
            return "template review: reviewed_clip_ids must be a list of distinct ids"
        if len(ids) < MIN_TEMPLATE_REVIEW_CLIPS:
            return f"template review: {len(ids)} reviewed clips (need >= {MIN_TEMPLATE_REVIEW_CLIPS})"
        d = rec.get("date")
        try:
            if not (isinstance(d, str) and DATE.match(d)):
                raise ValueError
            datetime.date.fromisoformat(d)
        except ValueError:
            return "template review: date must be YYYY-MM-DD"
        return None
    return "review record: scope must be 'template' or 'clip'"


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            where = f"{os.path.basename(path)}:{n}"
            try:
                out.append((where, json.loads(raw), None))
            except ValueError as e:
                out.append((where, None, f"invalid JSON: {e}"))
    return out


def read_reviews(paths):
    """(records [(where, rec)], problems [str])."""
    recs, problems = [], []
    for path in paths:
        for where, rec, perr in read_jsonl(path):
            why = perr or review_record_problem(rec)
            if why:
                problems.append(f"{where}: {why}")
            else:
                recs.append((where, rec))
    return recs, problems


def template_signature(e):
    l = e["line"]
    return (canon_claims(l["claims"]), canon(sorted(set(unmeasured_items(l["unmeasured"])))),
            canon(l["variant_conditions"]))


def resolve_reviews(entries, recs):
    """Validate template reviews against the entries and attach coverage to each entry:
    e['covered_by'] = [(where, verdict)], e['review_notes']. Returns per-record validity for the report."""
    by_id = {}
    for e in entries:
        if e.get("schema_ok") and isinstance(e["line"].get("id"), str):
            by_id.setdefault(e["line"]["id"], []).append(e)
    variant_cams = {}
    for e in entries:
        if e.get("schema_ok"):
            l = e["line"]
            variant_cams.setdefault((l["template_id"], l["template_variant"]), set()).add(l["camera"])
    status = []
    for where, rec in recs:
        if rec["scope"] == "clip":
            es = by_id.get(rec["id"], [])
            if len(es) != 1:
                status.append({"where": where, "valid": False, "why": f"clip id {rec['id']} found {len(es)} times"})
                continue
            e = es[0]
            l = e["line"]
            if rec["prompt_sha1"] != prompt_sha1(l["prompt"]) or rec["video_sha1"] != l["video_sha1"]:
                e["review_notes"].append(f"clip review {where} is stale (prompt or video changed since the review)")
                status.append({"where": where, "valid": False, "why": "stale: prompt_sha1 or video_sha1 differ"})
                continue
            e["covered_by"].append((where, rec["verdict"]))
            status.append({"where": where, "valid": True, "covers": 1})
            continue
        key = (rec["template_id"], rec["template_variant"])
        fam = rec["camera_family"]
        why, reviewed = None, []
        for cid in rec["reviewed_clip_ids"]:
            es = by_id.get(cid, [])
            if len(es) != 1:
                why = f"reviewed clip {cid} found {len(es)} times in the manifests"
                break
            e = es[0]
            l = e["line"]
            if (l["template_id"], l["template_variant"]) != key:
                why = f"reviewed clip {cid} has template {l['template_id']}/{l['template_variant']}"
            elif fam != "all" and l["camera"] != fam:
                why = f"reviewed clip {cid} has camera {l['camera']} (camera_family {fam})"
            elif l["evidence_type"] != "sim_state":
                why = f"reviewed clip {cid} is no_state (template reviews cover sim_state clips only)"
            elif e["problems"]:
                why = f"reviewed clip {cid} has hard problems: {e['problems'][:2]}"
            elif e.get("conditions_ok") is not True:
                why = f"reviewed clip {cid} does not satisfy its variant conditions"
            if why:
                break
            reviewed.append(e)
        if why is None:
            sigs = {template_signature(e) for e in reviewed}
            if len(sigs) != 1:
                why = "reviewed clips differ in claims, unmeasured items or variant_conditions"
        if why is None and fam == "all":
            missing = variant_cams.get(key, set()) - {e["line"]["camera"] for e in reviewed}
            if missing:
                why = f"camera_family 'all' but no reviewed clip of camera(s) {sorted(missing)}"
        if why:
            status.append({"where": where, "valid": False, "why": why})
            continue
        sig = template_signature(reviewed[0])
        prompts = {e["line"]["prompt"] for e in reviewed}
        n = 0
        for e in entries:
            if not e.get("schema_ok"):
                continue
            l = e["line"]
            if (l["template_id"], l["template_variant"]) != key or (fam != "all" and l["camera"] != fam):
                continue
            if l["evidence_type"] != "sim_state" or l.get("template_expected") is False or l.get("template_notes"):
                continue
            reasons = []
            if l["prompt"] not in prompts:
                reasons.append("its prompt is not the prompt of a reviewed clip")
            if template_signature(e) != sig:
                reasons.append("claims, unmeasured items or variant_conditions differ from the reviewed clips")
            if e.get("conditions_ok") is not True:
                reasons.append("its facts do not satisfy the variant conditions")
            if reasons:
                e["review_notes"].append(f"template review {where} does not cover it: {'; '.join(reasons)}")
                continue
            e["covered_by"].append((where, rec["verdict"]))
            n += 1
        status.append({"where": where, "valid": True, "covers": n})
    return status


# ----------------------------------------------------------------------------------------------- cross entry
def cross_entry_problems(entries):
    """Duplicates and split leakage, on typed keys only (malformed entries are skipped, never crash, audit M4)."""
    def s(e, k):
        l = e["line"]
        return l.get(k) if isinstance(l, dict) and isinstance(l.get(k), str) else None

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

    mark(lambda e: s(e, "id"), "id")
    mark(lambda e: e.get("video_real") or s(e, "video"), "video path")
    mark(lambda e: s(e, "video_sha1") if s(e, "video_sha1") and SHA1.match(s(e, "video_sha1")) else None,
         "video content (video_sha1)")

    def window(e):
        l = e["line"]
        if not isinstance(l, dict):
            return None
        cs = l.get("clip_start_s")
        if s(e, "episode_key") is None or s(e, "camera") is None or not (cs is None or is_num(cs)):
            return None
        return (l["episode_key"], l["camera"], cs)

    mark(window, "(episode_key, camera, clip_start_s)")
    splits = {}
    for e in entries:
        k, sp = s(e, "episode_key"), s(e, "split")
        if k is not None and sp in SPLITS:
            splits.setdefault(k, set()).add(sp)
    conflicts = {k: sorted(v) for k, v in splits.items() if len(v) > 1}
    for e in entries:
        k = s(e, "episode_key")
        if k in conflicts:
            e["problems"].append(f"episode_key {k} appears in several splits {conflicts[k]}")
    return conflicts


# ----------------------------------------------------------------------------------------------- allocation
ALLOCATION_DOC = """
alloc.json: {"split": "train", "sources": {source: n, ...}, "total": n (optional, = sum of sources),
             "tasks": {source: {task: n}} (optional), "cameras": {source: {camera: n}} (optional),
             "allow_partial_episodes": true | false (default true), "seed": 0}
Exact train counts. Every source with passing train clips must be listed (0 excludes it). A tasks/cameras entry for a
source must list every task/camera that has passing clips, and its counts must sum to the source count. Whole
episodes: all passing train clips of an episode (both cameras, all windows) are selected together or not at all;
allow_partial_episodes false also drops every episode with a clip that does not pass. Exact feasibility search
(dynamic programming over episode types with bitsets), not greedy; the chosen episodes within each (task, camera
pattern) type are those first in sha1(seed + episode_key) order. Fails if the counts cannot be met exactly.
"""


def allocation_problems(a):
    if not isinstance(a, dict):
        return ["allocation is not a JSON object"]
    out = []
    known = {"split", "sources", "total", "tasks", "cameras", "allow_partial_episodes", "seed", "note"}
    if set(a) - known:
        out.append(f"allocation: unknown keys {sorted(set(a) - known)}")
    if a.get("split", "train") != "train":
        out.append("allocation: only split 'train' is supported")
    src = a.get("sources")
    if not (isinstance(src, dict) and src and all(is_str(k) and is_int(v) and v >= 0 for k, v in src.items())):
        return out + ["allocation.sources must be {source: count >= 0}"]
    if "total" in a and a["total"] != sum(src.values()):
        out.append(f"allocation.total {a['total']} != sum of sources {sum(src.values())}")
    for key in ("tasks", "cameras"):
        sub = a.get(key, {})
        if not isinstance(sub, dict):
            out.append(f"allocation.{key} must be an object")
            continue
        for s, d in sub.items():
            if s not in src:
                out.append(f"allocation.{key}.{s}: unknown source")
            elif not (isinstance(d, dict) and d and all(is_str(k) and is_int(v) and v >= 0 for k, v in d.items())):
                out.append(f"allocation.{key}.{s} must be {{name: count >= 0}}")
            elif sum(d.values()) != src[s]:
                out.append(f"allocation.{key}.{s} sums to {sum(d.values())}, source count is {src[s]}")
    if not isinstance(a.get("allow_partial_episodes", True), bool) or not is_int(a.get("seed", 0)):
        out.append("allocation: allow_partial_episodes must be true/false and seed an integer")
    return out


class _Grid:
    """Bitset over integer vectors s with 0 <= s_d <= cap_d; width 2*cap_d + 1 per dimension so that adding a vector
    u with u_d <= cap_d never carries into the next dimension (overflowing states are masked out)."""

    def __init__(self, caps):
        self.caps = list(caps)
        self.strides, s = [], 1
        for c in caps:
            self.strides.append(s)
            s *= 2 * c + 1
        self.nbits = s
        valid = (1 << (caps[0] + 1)) - 1  # dimension 0: values 0..cap_0
        for d in range(1, len(caps)):
            have, st = 1, self.strides[d]  # valid holds `have` copies of the lower block along dimension d
            while have < caps[d] + 1:
                add = min(have, caps[d] + 1 - have)
                valid |= (valid & ((1 << (add * st)) - 1)) << (have * st)
                have += add
        self.valid = valid

    def index(self, v):
        return sum(x * st for x, st in zip(v, self.strides))

    def fits(self, v):
        return all(0 <= x <= c for x, c in zip(v, self.caps))


def solve_source(episodes, target, task_targets, cam_targets, cams):
    """Exact selection for one source. episodes: [(key, task, camvec)] (camvec = clip counts per camera in `cams`).
    Returns {key: True} for the chosen episodes, or (None, reason)."""
    dims_cam = cam_targets is not None
    caps = [cam_targets[c] for c in cams] if dims_cam else [target]

    def proj(task_total, camvec):
        return tuple(camvec) if dims_cam else (task_total,)

    groups = {}
    for key, task, camvec in episodes:
        groups.setdefault((task, tuple(camvec)), []).append(key)
    size = 1
    for c in caps:
        size *= 2 * c + 1
    if size > 2 * 10 ** 8:
        return None, "allocation search too large (camera counts span > 2e8 states); give fewer camera constraints"
    grid = _Grid(caps)
    steps = []  # each: list of (contribution vector, choice) alternatives
    if task_targets is None:
        merged = {}
        for (task, camvec), keys in groups.items():
            merged.setdefault(camvec, []).append((task, keys))
        for camvec, parts in sorted(merged.items()):  # binary splitting of the multiplicity: 1, 2, 4, ..., rest
            nclips, m = sum(camvec), 1
            left = sum(len(k) for _, k in parts)
            while left > 0:
                take = min(m, left)
                u = proj(take * nclips, [take * x for x in camvec])
                steps.append([((0,) * len(caps), ("merged", camvec, 0)), (u, ("merged", camvec, take))])
                left -= take
                m *= 2
    else:
        for task in sorted({t for t, _ in groups}):
            types = sorted((cv, keys) for (t, cv), keys in groups.items() if t == task)
            T = task_targets.get(task, 0)
            # per-task DP over (task total, camvec) -> choice vector
            states = {(0, (0,) * len(cams)): ()}
            for cv, keys in types:
                new = {}
                for (tot, acc), ch in states.items():
                    for x in range(len(keys) + 1):
                        nt = tot + x * sum(cv)
                        if nt > T:
                            break
                        na = tuple(a + x * c for a, c in zip(acc, cv))
                        new.setdefault((nt, na), ch + (x,))
                states = new
            alts = [(proj(tot, acc), ("task", task, tuple(zip([cv for cv, _ in types], ch))))
                    for (tot, acc), ch in states.items() if tot == T]
            alts = [a for a in alts if grid.fits(a[0])]
            if not alts:
                return None, f"task {task}: no whole-episode selection gives exactly {T} clips" + \
                    (" within the camera counts" if dims_cam else "")
            steps.append(alts)
    reach = [1]
    for alts in steps:
        cur, acc = reach[-1], 0
        for u, _ in alts:
            if grid.fits(u):
                acc |= cur << grid.index(u)
        reach.append(acc & grid.valid)
    goal = grid.index(caps)
    if not (reach[-1] >> goal) & 1:
        return None, "no whole-episode selection meets the counts exactly"
    picks, s = [], goal
    for i in range(len(steps) - 1, -1, -1):
        for u, choice in steps[i]:
            prev = s - grid.index(u)
            if grid.fits(u) and prev >= 0 and (reach[i] >> prev) & 1:
                picks.append(choice)
                s = prev
                break
        else:  # pragma: no cover (cannot happen: reach[i+1] was built from reach[i])
            return None, "internal error in backtracking"
    counts = {}
    for p in picks:
        if p[0] == "merged":
            counts[("merged", p[1])] = counts.get(("merged", p[1]), 0) + p[2]
        else:
            for cv, x in p[2]:
                counts[(p[1], cv)] = x
    return counts, groups


def allocate(entries, alloc):
    """(selected train entries, report dict) or (None, report with errors)."""
    seed = alloc.get("seed", 0)
    partial = alloc.get("allow_partial_episodes", True)
    rep = {"errors": [], "sources": {}}
    train_all = [e for e in entries if e.get("schema_ok") and e["line"]["split"] == "train"]
    bad_eps = {e["line"]["episode_key"] for e in train_all if e["status"] != "pass"}
    passing = [e for e in train_all if e["status"] == "pass" and (partial or e["line"]["episode_key"] not in bad_eps)]
    if not partial:
        rep["episodes_dropped_partial"] = len(bad_eps)
    srcs = sorted({e["line"]["source"] for e in passing})
    for s in srcs:
        if s not in alloc["sources"]:
            rep["errors"].append(f"source {s} has passing train clips but no allocation entry (use 0 to exclude it)")
    selected = []
    for src, target in sorted(alloc["sources"].items()):
        pool = [e for e in passing if e["line"]["source"] == src]
        eps = {}
        for e in pool:
            eps.setdefault(e["line"]["episode_key"], []).append(e)
        tasks = sorted({e["line"]["task"] for e in pool})
        cams = sorted({e["line"]["camera"] for e in pool})
        tt = alloc.get("tasks", {}).get(src)
        ct = alloc.get("cameras", {}).get(src)
        row = {"requested": target, "passing_clips": len(pool), "passing_episodes": len(eps)}
        rep["sources"][src] = row
        err = None
        if any(len({e["line"]["task"] for e in es}) > 1 for es in eps.values()):
            err = "an episode has clips of several tasks"
        if tt is not None and set(tasks) - set(tt):
            err = f"tasks {sorted(set(tasks) - set(tt))} have passing clips but no count (use 0)"
        if tt is not None and any(n > 0 and t not in tasks for t, n in tt.items()):
            err = f"tasks {sorted(t for t, n in tt.items() if n > 0 and t not in tasks)} are requested but have no " \
                  f"passing train clips"
        if ct is not None:
            if set(cams) - set(ct):
                err = f"cameras {sorted(set(cams) - set(ct))} have passing clips but no count (use 0)"
            elif any(n > 0 and c not in cams for c, n in ct.items()):
                err = f"cameras {sorted(c for c, n in ct.items() if n > 0 and c not in cams)} are requested but " \
                      f"have no passing train clips"
            cams = sorted(set(cams) | set(ct))
        if err:
            rep["errors"].append(f"source {src}: {err}")
            continue
        if target == 0:
            row["selected"] = 0
            continue
        episodes = [(k, es[0]["line"]["task"], [sum(1 for x in es if x["line"]["camera"] == c) for c in cams])
                    for k, es in eps.items()]
        counts, groups = solve_source(episodes, target, tt, ct, cams)
        if counts is None:
            rep["errors"].append(f"source {src}: {groups} (requested {target}, {len(pool)} passing clips in "
                                 f"{len(eps)} episodes)")
            continue
        order = lambda k: hashlib.sha1(f"{seed}:{k}".encode()).hexdigest()  # noqa: E731
        chosen = []
        for (task, cv), x in counts.items():
            if task == "merged":
                keys = [k for (t, c), ks in groups.items() if c == cv for k in ks]
            else:
                keys = groups.get((task, cv), [])
            chosen += sorted(keys, key=order)[:x]
        sel = [e for k in chosen for e in eps[k]]
        row["selected"] = len(sel)
        row["selected_episodes"] = len(chosen)
        if len(sel) != target:
            rep["errors"].append(f"source {src}: internal count mismatch {len(sel)} != {target}")
        if tt is not None:
            for t, n in tt.items():
                if sum(1 for e in sel if e["line"]["task"] == t) != n:
                    rep["errors"].append(f"source {src}: task {t} count mismatch")
        if ct is not None:
            for c, n in ct.items():
                if sum(1 for e in sel if e["line"]["camera"] == c) != n:
                    rep["errors"].append(f"source {src}: camera {c} count mismatch")
        selected += sel
    if any(e["status"] != "pass" or e.get("unresolved_review") for e in selected):
        rep["errors"].append("a selected clip has an unresolved review or is not passing")
    return (None if rep["errors"] else selected), rep


# ----------------------------------------------------------------------------------------------- run
def sort_key(e):
    l = e["line"]
    return (l["source"], l["episode_key"], l["camera"], l["clip_start_s"] or 0.0, l["id"])


def counts_of(es):
    out = {"clips": len(es), "episodes": len({e["line"]["episode_key"] for e in es}), "by_source": {},
           "by_source_task": {}, "by_source_camera": {}}
    for e in es:
        l = e["line"]
        out["by_source"][l["source"]] = out["by_source"].get(l["source"], 0) + 1
        k = f"{l['source']}/{l['task']}"
        out["by_source_task"][k] = out["by_source_task"].get(k, 0) + 1
        k = f"{l['source']}/{l['camera']}"
        out["by_source_camera"][k] = out["by_source_camera"].get(k, 0) + 1
    return out


def remove_outputs(out_dir):
    for name in [f"metadata_{s}.csv" for s in SPLITS] + ["dataset_revision.json"]:
        p = os.path.join(out_dir, name)
        if os.path.lexists(p):
            os.remove(p)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def run_check(root, manifest_paths, review_paths=None, allocation=None, allocation_path=None, out_dir=None,
              ffmpeg=None, check_format=True, max_penetration_mm=MAX_PENETRATION_MM):
    """Check all entries; with an allocation, export one dataset revision. Returns (report, exit code)."""
    root_real = os.path.realpath(os.path.expanduser(root))
    out_dir = os.path.realpath(os.path.expanduser(out_dir or root_real))
    exporting = allocation is not None
    os.makedirs(out_dir, exist_ok=True)
    if exporting:
        remove_outputs(out_dir)  # a failed attempt must never leave an older export in place (audit M5)
    if review_paths is None:
        review_paths = sorted({os.path.join(os.path.dirname(p), "reviews.jsonl") for p in manifest_paths})
        review_paths = [p for p in review_paths if os.path.isfile(p)]
    entries = []
    for path in manifest_paths:
        for where, line, perr in read_jsonl(path):
            e = new_entry(where, line)
            entries.append(e)
            if perr:
                e["problems"].append(perr)
                continue
            try:
                meta, fp = None, []
                if fields_typed(line):
                    real, _ = resolve_inside(root_real, line["video"])
                    e["video_real"] = real
                    fp, e["format"], meta, e["png"] = file_checks(root_real, line, ffmpeg, check_format)
                fill_entry(e, check_line(line, meta, max_penetration_mm), fp)
            except Exception as ex:  # one malformed entry must never stop the run
                e["problems"].append(f"checker error: {ex!r}")
                e["schema_ok"] = False
    conflicts = cross_entry_problems(entries)
    recs, review_file_problems = read_reviews(review_paths)
    review_status = resolve_reviews(entries, recs)
    for e in entries:  # template reviews never cover no_state clips or clips with template warnings (clip reviews)
        e["status"] = final_status(e)
    report = {
        "checker": CHECKER_VERSION, "checker_sha256": sha256_file(os.path.abspath(__file__)),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": root_real, "out": out_dir,
        "manifests": {p: sha256_file(p) for p in manifest_paths},
        "reviews": {p: sha256_file(p) for p in review_paths},
        "review_file_problems": review_file_problems, "review_records": review_status,
        "settings": {"max_penetration_mm": max_penetration_mm, "check_format": check_format,
                     "ffmpeg": ffmpeg_version(ffmpeg_exe(ffmpeg)) if check_format else None,
                     "format": {k: str(v) for k, v in FORMAT.items()},
                     "thresholds": {k: globals()[k] for k in (
                         "MOVE_CM", "LIFT_CM", "STILL_CM", "LOWER_CM", "JOINT_CHANGE_MIN", "END_REST_S",
                         "REST_SPEED_CM_S", "REST_DZ_MM", "JOINT_LIMIT_FRAC", "JOINT_LIMIT_ABS", "STILL_AT_START_S",
                         "ONSET_CM", "ORDER_TOL_S", "MIN_TEMPLATE_REVIEW_CLIPS", "PNG_MEAN_TOL", "PNG_BIG_LEVELS",
                         "PNG_BIG_FRAC")}},
        "split_conflicts": conflicts,
        "summary": {},
        "allocation": None, "export": None,
        "entries": [],
    }
    for e in entries:
        l = e["line"] if isinstance(e["line"], dict) else {}
        g = lambda k: l.get(k) if isinstance(l.get(k), str) else None  # noqa: E731
        row = report["summary"].setdefault(g("source") or "(unknown)", {"total": 0, "pass": 0, "needs_review": 0,
                                                                         "fail": 0})
        row["total"] += 1
        row[e["status"]] += 1
        report["entries"].append({
            "where": e["where"], "id": g("id"), "source": g("source"), "task": g("task"), "camera": g("camera"),
            "split": g("split"), "template": [g("template_id"), g("template_variant")], "status": e["status"],
            "problems": e["problems"], "review_needs": e["review_needs"], "covered_by": e["covered_by"],
            "review_notes": e["review_notes"], "notes": e["notes"], "items": e.get("items", []),
            "format": e["format"], "png": e["png"]})
    code = 1
    if exporting:
        export = {"errors": []}
        report["export"] = export
        if review_file_problems:
            export["errors"].append("reviews files have malformed records (see review_file_problems)")
        if not check_format:
            export["errors"].append("an export needs the format and PNG checks (do not pass --no-format)")
        selected, arep = (None, {"errors": []})
        if not export["errors"]:
            selected, arep = allocate(entries, allocation)
            export["errors"] += arep["errors"]
        report["allocation"] = {"requested": allocation, "result": arep}
        written = []
        try:
            if export["errors"]:
                raise RuntimeError("export refused")
            splits = {"train": sorted(selected, key=sort_key)}
            for s in ("val", "test"):
                splits[s] = sorted([e for e in entries if e["status"] == "pass" and e["line"]["split"] == s],
                                   key=sort_key)
            seen = {}
            for s, es in splits.items():
                for e in es:
                    seen.setdefault(e["line"]["episode_key"], set()).add(s)
            if any(len(v) > 1 for v in seen.values()):
                raise RuntimeError("an episode reached two exported splits")
            os.makedirs(out_dir, exist_ok=True)
            csv_hashes = {}
            for s in SPLITS:
                path = os.path.join(out_dir, f"metadata_{s}.csv")
                tmp = path + ".tmp"
                with open(tmp, "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=["video", "prompt"])
                    w.writeheader()
                    w.writerows({"video": e["line"]["video"], "prompt": e["line"]["prompt"]} for e in splits[s])
                os.replace(tmp, path)
                written.append(path)
                csv_hashes[os.path.basename(path)] = sha256_file(path)
            for e in splits["train"]:
                e["selected_train"] = True
            for row, e in zip(report["entries"], entries):
                row["selected_train"] = e.get("selected_train", False)
            export.update({"counts": {s: counts_of(es) for s, es in splits.items()}, "csv_sha256": csv_hashes})
            rpath = os.path.join(out_dir, "check_report.json")
            write_json(rpath, report)
            written.append(rpath)
            revision = {
                "checker": CHECKER_VERSION, "checker_sha256": report["checker_sha256"],
                "created_utc": report["created_utc"], "root": root_real, "out": out_dir,
                "allocation": allocation, "allocation_file": allocation_path,
                "allocation_sha256": sha256_file(allocation_path) if allocation_path else None,
                "counts": export["counts"], "csv_sha256": csv_hashes,
                "check_report_sha256": sha256_file(rpath), "manifests_sha256": report["manifests"],
                "reviews_sha256": report["reviews"], "ffmpeg": report["settings"]["ffmpeg"],
                "train_episode_keys_sha256": hashlib.sha256("\n".join(sorted(
                    {e["line"]["episode_key"] for e in splits["train"]})).encode()).hexdigest()}
            write_json(os.path.join(out_dir, "dataset_revision.json"), revision)
            code = 0
        except Exception as ex:  # any export error: no CSVs and no revision remain
            if str(ex) != "export refused":
                export["errors"].append(f"export error: {ex!r}")
            remove_outputs(out_dir)
            write_json(os.path.join(out_dir, "check_report.json"), report)
    else:
        write_json(os.path.join(out_dir, "check_report.json"), report)
        code = 0 if entries and all(e["status"] == "pass" for e in entries) else 1
    return report, code


def final_status(e):
    """pass / needs_review / fail from the problems, the review needs and the covering reviews of one entry."""
    verdicts = [v for _, v in e["covered_by"]]
    e["unresolved_review"] = False
    if e["problems"]:
        return "fail"
    if "fail" in verdicts:
        e["problems"].append(f"review verdict fail: {[w for w, v in e['covered_by'] if v == 'fail']}")
        return "fail"
    if e["review_needs"] and not verdicts:
        e["unresolved_review"] = True
        return "needs_review"
    return "pass"


def new_entry(where, line):
    return {"where": where, "line": line, "problems": [], "review_needs": [], "notes": [], "format": {}, "png": {},
            "covered_by": [], "review_notes": [], "schema_ok": False, "conditions_ok": None, "items": []}


def fill_entry(e, r, file_problems=()):
    """Add the result r of check_line (and the file problems) to entry e."""
    e["schema_ok"] = r["schema_ok"]
    e["problems"] += r["problems"] + list(file_problems)
    e["review_needs"] += r["review_needs"]
    e["notes"] += r["notes"] + r["conditions"]
    e["conditions_ok"] = r["conditions_ok"]
    e["items"] = sorted({d["item"] for d in r["detections"]})
    return e


def fields_typed(line):
    """True if line is an object with every schema field present and of the right type (safe to index)."""
    return isinstance(line, dict) and all(k in line and TYPE_OK[kind](line[k]) for k, kind in FIELD_TYPES.items())


# ----------------------------------------------------------------------------------------------- helpers for pipelines
def make_line(root, fields, max_penetration_mm=MAX_PENETRATION_MM):
    """Build one schema-3 manifest line from `fields` (all manifest fields except schema_version, facts,
    clip_start_s (sim_state), prompt, sidecar_sha1 and video_sha1, which are filled from the files) and run every check
    that needs no video decoding. Returns (line, result of check_line); the caller decides what to do with problems."""
    root = os.path.expanduser(root)
    line = dict(fields)
    video = os.path.join(root, line["video"])
    sidecar = os.path.splitext(video)[0] + ".json"
    meta = None
    if os.path.isfile(sidecar):
        with open(sidecar) as fh:
            meta = json.load(fh)
        line["sidecar_sha1"] = sha1_file(sidecar)
    else:
        line["sidecar_sha1"] = None
    if line.get("evidence_type") == "sim_state" and meta is not None:
        line["facts"] = meta["facts"]
        line["clip_start_s"] = round(meta["episode"]["clip_start_s"], 3)
    else:
        line.setdefault("facts", None)
    line.update(schema_version=MANIFEST_SCHEMA, prompt=f"{line['scene_text']} {line['action_text']}",
                video_sha1=sha1_file(video))
    return line, check_line(line, meta, max_penetration_mm)


def clip_review(line, reviewer, verdict, note, date=None):
    """A clip review record bound to the line's current prompt and video."""
    rec = {"scope": "clip", "id": line["id"], "prompt_sha1": prompt_sha1(line["prompt"]),
           "video_sha1": line["video_sha1"], "reviewer": reviewer, "verdict": verdict, "note": note}
    if date:
        rec["date"] = date
    return rec


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--manifests", nargs="+", required=True,
                   help="manifest files (relative to root or absolute); no glob, so backups are never read")
    p.add_argument("--reviews", nargs="*", default=None,
                   help="review files (default: reviews.jsonl next to each manifest, if present)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--allocation", help="alloc.json: exact train counts (exports a dataset revision)")
    g.add_argument("--check-only", action="store_true", help="only write check_report.json")
    p.add_argument("--out", default=None, help="output folder for CSVs, report and revision (default ROOT)")
    p.add_argument("--ffmpeg", default=None)
    p.add_argument("--no-format", action="store_true", help="skip ffmpeg format and PNG checks (no export)")
    p.add_argument("--max_penetration_mm", type=float, default=MAX_PENETRATION_MM)
    a = p.parse_args(argv)
    root = os.path.expanduser(a.root)

    def path_of(m):
        return os.path.realpath(m if os.path.isabs(m) else os.path.join(root, m))

    manifests = [path_of(m) for m in a.manifests]
    reviews = None if a.reviews is None else [path_of(r) for r in a.reviews]
    errors = []
    if len(set(manifests)) != len(manifests):
        errors.append("a manifest is listed twice")
    errors += [f"manifest not found: {m}" for m in manifests if not os.path.isfile(m)]
    errors += [f"reviews file not found: {r}" for r in (reviews or []) if not os.path.isfile(r)]
    if not (math.isfinite(a.max_penetration_mm) and POLICY["penetration_tol_mm"] <= a.max_penetration_mm <= 100):
        errors.append("--max_penetration_mm must be finite and within [3, 100] mm")
    if not os.path.isdir(root):
        errors.append(f"root not found: {root}")
    allocation = None
    if a.allocation:
        try:
            with open(a.allocation) as fh:
                allocation = json.load(fh)
            errors += allocation_problems(allocation)
        except (OSError, ValueError) as e:
            errors.append(f"allocation unreadable: {e}")
        if a.no_format:
            errors.append("--no-format cannot be used with --allocation")
    if errors:
        for err in errors:
            print("ERROR:", err)
        if a.allocation and os.path.isdir(os.path.expanduser(a.out or root)):
            remove_outputs(os.path.realpath(os.path.expanduser(a.out or root)))
        return 2
    report, code = run_check(root, manifests, reviews, allocation, a.allocation and os.path.realpath(a.allocation),
                             a.out, a.ffmpeg, not a.no_format, a.max_penetration_mm)
    for src, row in sorted(report["summary"].items()):
        print(f"source {src}: {row}")
    for prob in report["review_file_problems"]:
        print("REVIEW FILE:", prob)
    if report["export"] is not None:
        for err in report["export"]["errors"]:
            print("EXPORT ERROR:", err)
        print("exported:", report["export"].get("counts", {}).get("train", {}).get("by_source") if code == 0
              else "nothing (no CSV and no revision written)")
    print("report:", os.path.join(report["out"], "check_report.json"), "exit", code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
