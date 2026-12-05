"""Action texts and structured claims for MimicGen clips (simclip v2 facts): one template per task.

Each template is f(facts, meta) -> (action_text, claims, expected, notes):
    action_text  1-3 present-tense sentences about what happens inside the 5-s clip
    claims       [{"type", "object", "target"}] checked by check_dataset.py v2 (see its CLAIM_RULES_DOC): one claim per
                 statement that a claim type can express; every action verb of the text is covered by a claim
    expected     True if the facts match what the template expects for this task's default window; False means
                 the clip must be viewed (frame sheet) before it is used
    notes        which expectation failed

facts: v2 facts (touch_s, grasp_s, rise_cm, start/end_supports, start/end_pos_m, articulations with move_s).
meta: the clip's ID.json plus meta["bodies"][name] = {"start": xyz, "end": xyz} for every non-robot body (m), used
for geometric relations that no contact shows (nut around a peg, block inside the base, pot on the red mat).
Clip clock: 0 .. 5 s (121 frames at 24 fps).
"""
import numpy as np

CLIP_S = 5.0
FPS = 24.0
EDGE_S = 0.15  # an interval that starts within EDGE_S of 0 (or ends within EDGE_S of 5 s) touches the clip edge
GAP_S = 0.25   # touch intervals closer than this are merged (contact can drop for a few frames)
FAR_M = 0.05   # horizontal travel (m) above which the text says "carries ... to ..."


# ----------------------------------------------------------------------------------------------- fact helpers
def contact_intervals(facts, obj):
    """touch_s with gaps <= GAP_S merged."""
    out = []
    for a, b in facts["objects"][obj]["touch_s"]:
        if out and a - out[-1][1] <= GAP_S:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def grasped(facts, obj):
    return bool(facts["objects"][obj]["grasp_s"])


def gripper_at_end(facts, obj):
    return bool(set(facts["gripper_bodies"]) & set(facts["objects"][obj]["end_supports"]))


def held_at_start(facts, obj):
    iv = contact_intervals(facts, obj)
    return bool(iv) and iv[0][0] <= EDGE_S and grasped(facts, obj)


def held_at_end(facts, obj):
    return gripper_at_end(facts, obj)


def grasped_in_clip(facts, obj):
    """A gripper contact starts inside the clip (not at its first frame) and the object is grasped."""
    return any(a > EDGE_S for a, _ in contact_intervals(facts, obj)) and grasped(facts, obj)


def first_hold_end_s(facts, obj):
    """End of the first (merged) gripper-contact interval: when the object is let go the first time. Travel for
    "carries ... to" is measured up to here, not up to the last contact (in Mug Cleanup the gripper touches the mug
    again while the drawer closes, which moved it with the drawer; review of mug_cleanup demo_88 and others)."""
    iv = contact_intervals(facts, obj)
    return iv[0][1] if iv else CLIP_S


def first_contact_s(facts, obj):
    iv = contact_intervals(facts, obj)
    return iv[0][0] if iv else 0.0


def last_release_s(facts, obj):
    """End of the last gripper contact if the object was grasped and no gripper body touches it at the end."""
    iv = contact_intervals(facts, obj)
    if not iv or not grasped(facts, obj) or gripper_at_end(facts, obj):  # same rule as the checker's release
        return None
    return iv[-1][1]


def supports(facts, obj, which):
    return set(facts["objects"][obj][f"{which}_supports"])


def lifted(facts, obj):
    return facts["objects"][obj]["rise_cm"] >= 2.0


def moved(facts, obj, cm=2.0):
    return facts["objects"][obj]["moved_cm"] >= cm


def joint_change(facts, name):
    return facts["articulations"][name]["change"]


def pos_at(meta, obj, t):
    """World position (m) of a free object's body origin at clip time t (s)."""
    c = meta["objects"][obj]["center_world"]
    return np.asarray(c[min(len(c) - 1, max(0, int(round(t * FPS))))])


def bpos(meta, name, which):
    """Position of any body at the first ("start") or last ("end") frame."""
    if name in meta["objects"]:
        return pos_at(meta, name, 0.0 if which == "start" else CLIP_S)
    return np.asarray(meta["bodies"][name][which])


def rel(meta, a, b, which):
    """(horizontal distance, height difference a - b) in m."""
    d = bpos(meta, a, which) - bpos(meta, b, which)
    return float(np.linalg.norm(d[:2])), float(d[2])


def resting_on(facts, meta, a, b, which):
    """Object a touches b (b in a's supports) and a's center is above b's center (the place_on / on rule)."""
    return b in supports(facts, a, which) and rel(meta, a, b, which)[1] > 0


def horizontal_travel(meta, obj, t0, t1):
    return float(np.linalg.norm(pos_at(meta, obj, t1)[:2] - pos_at(meta, obj, t0)[:2]))


# ----------------------------------------------------------------------------------------------- text builder
class Out:
    def __init__(self):
        self.sentences, self.claims, self.notes = [], [], []

    def claim(self, typ, obj, target=None):
        c = {"type": typ, "object": obj, "target": target}
        if c not in self.claims:
            self.claims.append(c)

    def say(self, sentence, *claims):
        self.sentences.append(sentence)
        for c in claims:
            self.claim(*c)

    def need(self, ok, note):
        if not ok:
            self.notes.append(note)

    def result(self):
        if not self.sentences:  # never return an empty text (the clip is then flagged for viewing)
            self.notes.append("no template sentence applies")
            self.sentences.append("The robot arm works above the table.")
        return " ".join(self.sentences), self.claims, not self.notes, self.notes


def join(verbs):
    if len(verbs) == 1:
        return verbs[0]
    if len(verbs) == 2:
        return f"{verbs[0]} and {verbs[1]}"
    return ", ".join(verbs[:-1]) + ", and " + verbs[-1]


def robot_head(facts):
    """Subject of the first sentence; 'is still at first, then' when the clip starts with > 0.5 s of padding."""
    return "The robot arm is still at first, then " if facts["pad_start_s"] > 0.5 else "The robot arm "


def pick_place(o, facts, meta, obj, new_np, it_np, place=None, far=None, release=True):
    """Sentences for one handled object. Verb templates use {x} for the object reference.
    place: (verb_template, verb_template_after_far or None, claim tuple, placed: bool)
    far:   (verb_template, claim tuple) said when the object travels more than FAR_M while held
    Returns False if the object is not grasped in the clip (nothing said)."""
    held0, grasp = held_at_start(facts, obj), grasped_in_clip(facts, obj)
    if not held0 and not grasp:
        return False
    rel_s = last_release_s(facts, obj)
    t0 = 0.0 if held0 else first_contact_s(facts, obj)
    is_far = far is not None and horizontal_travel(meta, obj, t0, first_hold_end_s(facts, obj)) > FAR_M
    verbs = []  # (template, claim)
    if lifted(facts, obj):
        verbs.append(("lifts {x}", ("lift", obj)))
    if is_far:
        verbs.append(far)
    if place is not None and place[3]:
        verbs.append(((place[1] if is_far and place[1] else place[0]), place[2]))
    if release and rel_s is not None and (place is None or place[3]):
        verbs.append(("lets go of {x}", ("release", obj)))
    if held0:
        o.say(f"The robot arm already holds {new_np}.", ("grasp", obj))
        if verbs:
            texts = [v.format(x=it_np if k == 0 else "it") for k, (v, _) in enumerate(verbs)]
            o.say("It " + join(texts) + ".", *[c for _, c in verbs])
    else:
        texts = [f"grasps {new_np}"] + [v.format(x="it") for v, _ in verbs]
        o.say(robot_head(facts) + join(texts) + ".", ("grasp", obj), *[c for _, c in verbs])
    return True


# ----------------------------------------------------------------------------------------------- Stack
def just_above(meta, a, b, dz_rest):
    """At the last frame a's center is within 3 cm of b's center horizontally and a's bottom is 0-3 cm above b's top
    (dz_rest = center height difference when a rests on b). MimicGen episodes end as soon as the success check
    (contacts within the geom margin) passes, so in many Stack clips the cube is still a few millimetres above the
    other cube in the last frame: released and falling, or still touched by one finger."""
    xy, dz = rel(meta, a, b, "end")
    return xy < 0.03 and -0.002 <= dz - dz_rest < 0.03


def place_variant(facts, meta, a, b, dz_rest, target_np, after_far=None):
    """place tuple for pick_place: on b (place_on), released just above b (release), or lowered to just above b
    while one finger still touches it (moves); (None, None, None, False) if none applies."""
    if resting_on(facts, meta, a, b, "end"):
        return (f"places {{x}} on top of {target_np}", after_far and "places {x} on top of it", ("place_on", a, b),
                True)
    if just_above(meta, a, b, dz_rest) and last_release_s(facts, a) is not None:
        return (f"lets go of {{x}} just above {target_np}", after_far and "lets go of {x} just above it",
                ("release", a), True)
    if just_above(meta, a, b, dz_rest) and gripper_at_end(facts, a) and moved(facts, a):
        return (f"lowers {{x}} to just above {target_np}", after_far and "lowers {x} to just above it",
                ("moves", a), True)
    if moved(facts, a) and rel(meta, a, b, "end")[0] < 0.08:  # ends at b's side or edge (viewed: Stack d1 demo_782)
        return (f"moves {{x}} to {target_np}", after_far and "moves {x} to it", ("moves", a), True)
    return (None, None, None, False)


def pushed_sentence(o, facts, obj, np_):
    """An object that the handled object or the gripper pushes: 2-5 cm 'moves a little', >= 5 cm 'slides along the
    table' (claim moves). Returns True if the object moves less than 5 cm."""
    m = facts["objects"][obj]["moved_cm"]
    if 2.0 <= m < 5.0:
        o.say(f"{np_} moves a little.", ("moves", obj))
    elif m >= 5.0:
        o.say(f"{np_} slides along the table.", ("moves", obj))
    return m < 5.0


def stack(facts, meta):
    """cubeA: small red 4 cm cube; cubeB: larger green 5 cm cube. Default window: grasp, lift, place on B (or let go
    of it, or lower it, just above B: see just_above)."""
    A, B = "cubeA_main", "cubeB_main"
    o = Out()
    place = place_variant(facts, meta, A, B, 0.045, "the larger green cube")
    o.need(place[3], "red cube neither on nor just above the green cube at the end")
    o.need(lifted(facts, A), "red cube rises < 2 cm")
    o.need(not held_at_start(facts, A), "red cube already held at the first frame")
    o.need(grasped_in_clip(facts, A) or held_at_start(facts, A), "red cube not grasped")
    said = pick_place(o, facts, meta, A, "the small red cube", "the red cube", place=place, release=False)
    if not said:
        o.say("A small red cube and a larger green cube lie on the table.")
    o.need(pushed_sentence(o, facts, B, "The larger green cube"), "green cube moves >= 5 cm")
    return o.result()


def stack_three(facts, meta):
    """cubeA small red, cubeB larger green, cubeC small blue (4, 5, 4 cm). Task: A onto B, then C onto A.
    Default window (last 5 s): A already on B; the robot grasps C, lifts it and places it on A."""
    A, B, C = "cubeA_main", "cubeB_main", "cubeC_main"
    o = Out()
    ab0, ab1 = resting_on(facts, meta, A, B, "start"), resting_on(facts, meta, A, B, "end")
    place = place_variant(facts, meta, C, A, 0.04, "the red cube", after_far=True)
    o.need(ab0 and ab1, "red cube not on the green cube for the whole clip")
    o.need(place[3], "blue cube neither on nor just above the red cube at the end")
    o.need(held_at_start(facts, C) or grasped_in_clip(facts, C), "blue cube not grasped")
    if ab0:
        o.say("A small red cube already sits on top of a larger green cube.", ("on", A, B))
    else:
        pick_place(o, facts, meta, A, "a small red cube", "the red cube",
                   place=("places {x} on top of a larger green cube", None, ("place_on", A, B), ab1), release=False)
    said = pick_place(o, facts, meta, C, "a small blue cube", "the blue cube", place=place,
                      far=("moves {x} over the red cube", ("moves", C)), release=False)
    if not said and not o.sentences:
        o.say("A small red cube, a larger green cube and a small blue cube lie on the table.")
    if moved(facts, A) and moved(facts, B) and ab1:  # the two stacked cubes are pushed together
        o.need(facts["objects"][A]["moved_cm"] < 5.0, "red and green cubes move >= 5 cm")
        if facts["objects"][A]["moved_cm"] < 5.0:
            o.say("The red and green cubes move a little together.", ("moves", A), ("moves", B))
    else:
        o.need(pushed_sentence(o, facts, A, "The red cube") and pushed_sentence(o, facts, B, "The larger green cube"),
               "red or green cube moves >= 5 cm")
    return o.result()


# ----------------------------------------------------------------------------------------------- Square
def square(facts, meta):
    """SquareNut_main: brown square nut with a handle; peg1: brown square peg; peg2: gray round peg (both fixed).
    RoundNut_main is parked out of view (in_view_frac 0) and is never named. Default window: the robot grasps the
    nut, carries it to the square peg and lowers it over the peg. The nut usually rests on the table around the peg
    without touching it, so the relation is checked geometrically (claim insert only if the peg is a support)."""
    N = "SquareNut_main"
    o = Out()
    xy, dz = rel(meta, N, "peg1", "end")
    around = xy < 0.02 and -0.04 < dz < 0.0
    o.need(around, f"nut not around the square peg at the end (xy {xy:.3f} m, dz {dz:.3f} m)")
    o.need(held_at_start(facts, N) or grasped_in_clip(facts, N), "nut not grasped")
    o.need(last_release_s(facts, N) is not None, "nut not released inside the clip")
    place_claim = ("insert", N, "peg1") if "peg1" in supports(facts, N, "end") else ("moves", N)
    said = pick_place(o, facts, meta, N, "a brown square nut with a handle", "the nut",
                      place=("lowers {x} over the brown square peg so that the peg goes through its hole",
                             "lowers {x} so that the peg goes through its hole", place_claim, around),
                      far=("carries {x} to the brown square peg", ("moves", N)))
    if not said:
        o.say("A brown square nut with a handle lies on the table.")
    o.say("A gray round peg stands nearby.")
    return o.result()


# ----------------------------------------------------------------------------------------------- Three Piece Assembly
def three_piece_assembly(facts, meta):
    """base_root: red base; piece_1_root: red block that sits in the middle of the base (it touches the table through
    the base's hole, not the base); piece_2_root: red piece that goes on top. Default window: piece_1 already in the
    base; the robot grasps piece_2 and lowers it onto the block (the end contact is with the base or the block)."""
    B, P1, P2 = "base_root", "piece_1_root", "piece_2_root"
    o = Out()
    xy, dz = rel(meta, P1, B, "start")
    p1_in0 = xy < 0.015 and abs(dz - 0.032) < 0.01
    xy2, dz2 = rel(meta, P2, P1, "end")
    tgt = next((t for t in (P1, B) if resting_on(facts, meta, P2, t, "end")), None)
    p2_on1 = tgt is not None and xy2 < 0.02 and abs(dz2 - 0.067) < 0.01
    o.need(p1_in0, "first block not in the base at the first frame")
    o.need(p2_on1, "second piece not on the block at the end")
    o.need(held_at_start(facts, P2) or grasped_in_clip(facts, P2), "second piece not grasped")
    o.need(not moved(facts, B) and not moved(facts, P1), "base or first block moves >= 2 cm")
    if p1_in0:
        o.say("A red block already sits in the middle of a red base on the table.")
    said = pick_place(o, facts, meta, P2, "a second red piece", "the piece",
                      place=("lowers {x} onto the block in the base", None, ("place_on", P2, tgt or P1), p2_on1),
                      far=("carries {x} over the base", ("moves", P2)))
    if not said and not o.sentences:
        o.say("Red assembly pieces lie on the table.")
    return o.result()


# ----------------------------------------------------------------------------------------------- Coffee (+ Preparation)
HOLDER_BODIES = ("coffee_machine_pod_holder_cup_base_main", "coffee_machine_pod_holder_cup_body_root",
                 "coffee_machine_pod_holder_holder_main")


def _coffee_core(o, facts, meta, machine_np="a black coffee machine"):
    P, M, LID = "coffee_pod_main", "coffee_machine_root", "coffee_machine_lid_main_joint0"
    LID_BODY = "coffee_machine_lid_main"
    lid_d = joint_change(facts, LID)
    lid_end = facts["articulations"][LID]["end"]
    closes = lid_d < -1.0 and lid_end < np.radians(15)
    holder = next((h for h in HOLDER_BODIES if h in supports(facts, P, "end")), None)
    in_holder = holder is not None
    rel_s = last_release_s(facts, P)
    touches_lid = any(a >= (rel_s or 0.0) for a, _ in contact_intervals(facts, M))  # robot touches the machine
    o.need(held_at_start(facts, P), "pod not held at the first frame")
    o.need(rel_s is not None, "pod not released inside the clip")
    o.need(in_holder, "pod not in the holder at the end")
    o.need(closes, f"lid does not close (change {lid_d:.2f} rad, end {lid_end:.2f} rad)")
    o.need(not closes or touches_lid, "no gripper contact with the machine while the lid closes")
    if held_at_start(facts, P):
        far = horizontal_travel(meta, P, 0.0, first_hold_end_s(facts, P)) > FAR_M
        # "near" (not "next to the machine"): in the agentview camera the sideways offset points toward the camera
        # and is not visible (review of coffee_preparation demo_153 and others)
        where = "near" if far else "just above"
        o.say(f"The robot arm already holds a small white coffee pod {where} the red pod holder of {machine_np}.",
              ("grasp", P))
        if in_holder:
            verbs = [("carries the pod to the holder", ("moves", P)),
                     ("lowers it in", ("insert", P, holder))] if far else \
                [("lowers the pod into the holder", ("insert", P, holder))]
            if rel_s is not None:
                verbs.append(("lets go of it", ("release", P)))
            o.say("It " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
        elif moved(facts, P):
            o.say("It moves the pod over the machine.", ("moves", P))
    elif grasped_in_clip(facts, P):
        verbs = [("grasps a small white coffee pod", ("grasp", P))]
        if lifted(facts, P):
            verbs.append(("lifts it", ("lift", P)))
        if in_holder:
            verbs.append((f"puts it into the red pod holder on top of {machine_np}", ("insert", P, holder)))
        o.say(robot_head(facts) + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    elif in_holder:
        o.say(f"A small white coffee pod sits in the red pod holder on top of {machine_np}.", ("in", P, holder))
    if closes:
        # pilot (coffee_d0 demo_12): the gripper touches the upright lid for about 0.1 s, then the lid swings shut.
        # Lid end > 0.1 rad: it rests tilted on the top of a pod that sticks out of the holder (review: coffee demos
        # 219, 307, 417, 460, 570, 811, 855 and coffee_preparation 22, 110 end at 0.13-0.25 rad; flat lids <= 0.08)
        shut = "closes over the holder" if lid_end <= 0.1 else "rests on the top of the pod, slightly open"
        if touches_lid and o.sentences and o.sentences[-1].startswith("It "):  # keep the text at <= 3 sentences
            o.sentences[-1] = o.sentences[-1][:-1] + f", then pushes the open gray lid, which swings down and {shut}."
            o.claim("touch", M)
            o.claim("close", LID_BODY, LID)
        elif touches_lid:
            o.say(f"Then it pushes the open gray lid, which swings down and {shut}.",
                  ("touch", M), ("close", LID_BODY, LID))
        else:
            o.say(f"Then the open gray lid swings down and {shut}.", ("close", LID_BODY, LID))


def coffee(facts, meta):
    """Default window (last 5 s): the pod is already held; the robot puts it into the holder, lets go, and the lid
    closes after a push."""
    o = Out()
    _coffee_core(o, facts, meta)
    return o.result()


def coffee_preparation(facts, meta):
    """Coffee task plus a beige mug (placed under the machine earlier) and a red cabinet whose drawer the robot
    opened earlier to take out the pod. Default window: as in Coffee."""
    o = Out()
    mug, drawer, joint = "mug_main", "CabinetObject_drawer_link", "CabinetObject_goal_slidey"
    mug_on = resting_on(facts, meta, mug, "coffee_machine_base_main", "start") and not moved(facts, mug)
    drawer_open_still = facts["articulations"][joint]["start"] < -0.05 and \
        facts["articulations"][joint]["max"] - facts["articulations"][joint]["min"] < 0.01
    o.need(mug_on, "mug not standing still on the machine base")
    o.need(drawer_open_still, "drawer not open and still")
    context = []
    if mug_on:
        context.append("A beige mug stands on the base of a black coffee machine")
        o.claim("on", mug, "coffee_machine_base_main")
    if drawer_open_still:
        context.append(("a" if context else "A") + " red cabinet with an open drawer stands near the machine")
        o.claim("still", drawer, joint)
    if len(context) == 2:
        context[0] += ","
    if context:  # scene context first; the machine is then already introduced
        o.say(join(context) + ".")
    _coffee_core(o, facts, meta, machine_np="the machine" if mug_on else "a black coffee machine")
    return o.result()


# ----------------------------------------------------------------------------------------------- drawer cleanup tasks
def _drawer_cleanup(facts, meta, obj, new_np, it_np, drawer, joint, cabinet_np, far_m=FAR_M):
    o = Out()
    d = joint_change(facts, joint)
    closes = d > 0.05 and facts["articulations"][joint]["end"] > -0.02
    rel_s = last_release_s(facts, obj)
    in_drawer = drawer in supports(facts, obj, "end")
    o.need(held_at_start(facts, obj), f"{it_np} not held at the first frame")
    o.need(rel_s is not None, f"{it_np} not released inside the clip")
    o.need(in_drawer, f"{it_np} not in the drawer at the end")
    o.need(closes, f"drawer does not close (change {d:.3f} m)")
    close_v = ("pushes the drawer closed", ("close", drawer, joint))
    if held_at_start(facts, obj):
        far = horizontal_travel(meta, obj, 0.0, first_hold_end_s(facts, obj)) > far_m
        where = "next to" if far else "above"
        o.say(f"The robot arm already holds {new_np} {where} the open drawer of {cabinet_np}.", ("grasp", obj))
        verbs = []
        if rel_s is not None and in_drawer:
            verbs = [(f"carries {it_np} over the drawer", ("moves", obj)), ("lowers it in", ("in", obj, drawer))] \
                if far else [(f"lowers {it_np} into the drawer", ("in", obj, drawer))]
            verbs.append(("lets go of it", ("release", obj)))
        if closes:
            verbs.append(close_v)
        if verbs:
            o.say("It " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    elif in_drawer and drawer in supports(facts, obj, "start"):
        # already in the drawer at the first frame (review of mug_cleanup demo_767: the gripper only touches the rim)
        o.say(f"{new_np[0].upper() + new_np[1:]} lies in the open drawer of {cabinet_np}.", ("in", obj, drawer))
        if closes:
            o.say(robot_head(facts) + "pushes the drawer closed.", close_v[1])
    elif grasped_in_clip(facts, obj):
        verbs = [(f"grasps {new_np}", ("grasp", obj))]
        if lifted(facts, obj):
            verbs.append(("lifts it", ("lift", obj)))
        if in_drawer:
            verbs.append((f"puts it into the open drawer of {cabinet_np}", ("in", obj, drawer)))
        if closes:
            verbs.append(close_v)
        o.say(robot_head(facts) + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    elif closes:
        if in_drawer and drawer in supports(facts, obj, "start"):
            o.say(f"{new_np[0].upper() + new_np[1:]} lies in the open drawer of {cabinet_np}.", ("in", obj, drawer))
        o.say(robot_head(facts) + "pushes the drawer closed.", close_v[1])
    return o.result()


def hammer_cleanup(facts, meta):
    """Default window (last 5 s): the hammer is already held; the robot puts it into the open drawer, lets go and
    pushes the drawer closed."""
    return _drawer_cleanup(facts, meta, "hammer_root", "a small hammer", "the hammer", "CabinetObject_drawer_link",
                           "CabinetObject_goal_slidey", "a red cabinet")


def mug_cleanup(facts, meta):
    """D0 mug: ShapeNet 3143a4ac ('beige round mug' in the MimicGen code). Default window as in Hammer Cleanup."""
    # far_m 7 cm: the mug moves 5.2-5.8 cm sideways while it is only lowered from above the drawer (review of demos
    # 88, 132, 351, 395, 460, 504, 614, 636, 724); clips carried from beside the drawer move >= 8.3 cm
    return _drawer_cleanup(facts, meta, "cleanup_object_main", "a beige mug", "the mug", "DrawerObject_drawer_link",
                           "DrawerObject_goal_slidey", "a red cabinet", far_m=0.07)


# ----------------------------------------------------------------------------------------------- Threading
def threading(facts, meta):
    """needle_obj_root: thin dark wooden needle (stick with a handle); tripod_obj_root: light wooden tripod with a
    small ring at its top. Default window: the needle is already held; its tip goes through the ring (usually
    without touching it, so insert is claimed only if the tripod is a support)."""
    N, T = "needle_obj_root", "tripod_obj_root"
    o = Out()
    o.need(held_at_start(facts, N), "needle not held at the first frame")
    o.need(held_at_end(facts, N), "needle not held at the last frame")
    o.need(not moved(facts, T), "tripod moves >= 2 cm")  # then a sentence says so (pushed_sentence)
    o.need(moved(facts, N), "needle moves < 2 cm")
    approach = float(np.linalg.norm(pos_at(meta, N, 0.0) - pos_at(meta, T, 0.0))
                     - np.linalg.norm(pos_at(meta, N, CLIP_S) - pos_at(meta, T, CLIP_S)))
    ins = [("insert", N, T)] if T in supports(facts, N, "end") else []
    if held_at_start(facts, N):
        if approach > 0.08:
            o.say("The robot arm already holds a thin dark wooden needle above the table.", ("grasp", N))
            o.say("It carries the needle to a small light wooden tripod and pushes the end of the needle through the small ring "
                  "at the top of the tripod.", ("moves", N), *ins)
        else:
            o.say("The robot arm already holds a thin dark wooden needle next to a small light wooden tripod.",
                  ("grasp", N))
            o.say("It slowly moves the needle and pushes the end of the needle through the small ring at the top of the tripod.",
                  ("moves", N), *ins)
    elif grasped_in_clip(facts, N):
        verbs = [("grasps a thin dark wooden needle", ("grasp", N))]
        if lifted(facts, N):
            verbs.append(("lifts it", ("lift", N)))
        if moved(facts, N):
            verbs.append(("moves it toward a small light wooden tripod with a small ring at its top", ("moves", N)))
        o.say(robot_head(facts) + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    else:
        o.say("A thin dark wooden needle and a small light wooden tripod with a small ring at its top are on the "
              "table.")
    pushed_sentence(o, facts, T, "The tripod")
    return o.result()


# ----------------------------------------------------------------------------------------------- Kitchen
def kitchen(facts, meta):
    """PotObject_root: gray pot; cube_bread_main: piece of bread; ServingRegionRed_main: red mat (a flat region
    without collision geoms, so 'on the mat' is checked geometrically and claimed as resting on the table);
    Button1_switch (joint Button1_hinge, +0.3 rad = on, -0.3 rad = off): black switch. The stove flame of the
    original environment is not rendered (not part of the saved state), so the text never says that the stove is on
    or off. Default window (last 5 s): the robot sets the pot with the bread down on the red mat (or it already
    stands there), then presses the switch. The pot handles touch the gripper only intermittently at the 1 mm
    tolerance, so 'holds' uses the merged touch intervals and needs grasp_s to be non-empty."""
    P, Br, S, J, MAT = "PotObject_root", "cube_bread_main", "Button1_switch", "Button1_hinge", "ServingRegionRed_main"
    o = Out()
    bread_in = P in supports(facts, Br, "start") and P in supports(facts, Br, "end")

    def on_mat(which):
        return rel(meta, P, MAT, which)[0] < 0.05

    sw = joint_change(facts, J)
    presses = abs(sw) >= 0.2  # full switch travel is about 0.6 rad; the direction is checked by viewing
    iv = contact_intervals(facts, P)
    held0 = bool(iv) and iv[0][0] <= EDGE_S
    # the robot handles the pot early in the clip (review of kitchen demos 0, 44, 285, ...: the pot is still being
    # set down on the mat, often with touch intervals that start after 0.15 s or flicker at the 1 mm tolerance)
    handled = bool(iv) and iv[0][0] <= 1.5 and moved(facts, P)
    travel = horizontal_travel(meta, P, 0.0, CLIP_S)
    released = last_release_s(facts, P) is not None
    on_mat_end = on_mat("end") and resting_on(facts, meta, P, "table", "end")
    o.need(bread_in, "bread not in the pot for the whole clip")
    o.need(on_mat_end, "pot not on the red mat at the end")
    o.need(sw <= -0.2, f"switch does not turn toward off (change {sw:.2f} rad)")
    o.need(not held_at_end(facts, P), "pot still touched at the end")
    press_s = ("reaches a black switch beside a black stove and presses it", ("press", S, J))
    inside = [("in", Br, P)] if bread_in else []
    with_bread = " with a piece of bread inside" if bread_in else ""
    if handled:
        verbs = []
        if held0 and grasped(facts, P):
            o.say(f"The robot arm already holds a gray pot{with_bread}.", ("grasp", P), *inside)
            if travel > FAR_M:
                verbs.append(("carries the pot to a red mat", ("moves", P)))
                if on_mat_end:
                    verbs.append(("sets it down there", ("place_on", P, "table")))
            elif on_mat_end:
                verbs.append(("sets the pot down on a red mat", ("place_on", P, "table")))
            if released:
                verbs.append(("lets go of it", ("release", P)))
            if verbs:
                o.say("It " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
        else:
            first = f"moves a gray pot{with_bread} to a red mat" if travel > FAR_M else \
                f"sets a gray pot{with_bread} down on a red mat"
            verbs = [(first, ("moves", P))]
            if released:
                verbs.append(("lets go of it", ("release", P)))
            o.say("The robot arm " + join([v for v, _ in verbs]) + ".", ("touch", P), *inside,
                  *[c for _, c in verbs])
            if on_mat_end:
                o.claim("place_on", P, "table")
        if presses:
            o.say(f"Then it {press_s[0]}.", press_s[1])
    else:
        if on_mat("start") and resting_on(facts, meta, P, "table", "start"):
            o.say(f"A gray pot{with_bread} stands on a red mat.", ("on", P, "table"), *inside)
        elif resting_on(facts, meta, P, "table", "start") and not moved(facts, P):
            o.say(f"A gray pot{with_bread} stands on the table.", ("on", P, "table"), *inside)
        if presses:
            o.say(robot_head(facts) + press_s[0] + ".", press_s[1])
    if not o.sentences:
        o.notes.append("no template sentence applies")
        o.say("A gray pot, a black stove and a black switch stand on the table.")
    return o.result()


TEMPLATES = {"stack": stack, "stack_three": stack_three, "square": square,
             "three_piece_assembly": three_piece_assembly, "coffee": coffee, "coffee_preparation": coffee_preparation,
             "hammer_cleanup": hammer_cleanup, "mug_cleanup": mug_cleanup, "threading": threading, "kitchen": kitchen}
