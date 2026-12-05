"""Action texts, claims and variant conditions for MimicGen clips under check_dataset v3 (manifest schema 3).

Every branch of a template is decided by a v3 claim evaluated with the checker's own evaluator (eval_claim on the
clip's per-frame evidence) or by a fact condition; each decision is stored in `variant_conditions` (the checker
evaluates them again). Decisions that no claim can measure (where an object is relative to another one: near /
just above / next to, on the red mat, around the peg) are made from body positions and recorded in the variant key;
their words go to `unmeasured` (the scan of the checker lists them) and are checked by viewing.

Endpoint rules (PIPELINE_GUIDE_v3, endpoint window = last 0.25 s):
    places/sets X on Y   only if place_on holds; otherwise "lowers X onto Y" (lower_onto) and, if the gripper still
                         grasps X in the last frame, ", still holding it" (held_at_end)
    closes / pushes ... closed   only if the joint is at its closed limit in the last frame (close); otherwise
                         "almost closed" (closing). Limits: MimicGen drawers closed = hi, coffee lid closed = lo
    already holds X      only if held_at_start (grasped in the first frame)
    lets go of X         only if release (grasped earlier, no gripper touch in the last 0.25 s)

f(facts, meta) -> dict(action_text, claims, variant_conditions, variant_key, notes). notes non-empty = template
warning (the clip then needs a clip review).
"""
import hashlib
import importlib.util
import json
import os

import numpy as np

_CHECKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checker", "v3_1", "check_dataset.py")  # v3.1 joint tolerances
_spec = importlib.util.spec_from_file_location("check_dataset_v3_1", _CHECKER)
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

CLIP_S, FPS = 5.0, 24.0
FAR_M = 0.05
HOLDER = ["coffee_machine_pod_holder_cup_base_main", "coffee_machine_pod_holder_cup_body_root",
          "coffee_machine_pod_holder_holder_main"]


def cl(typ, obj, target=None, limit=None):
    c = {"type": typ, "object": obj, "target": target}
    if limit is not None:
        c["limit"] = limit
    return c


def join(verbs):
    if len(verbs) == 1:
        return verbs[0]
    if len(verbs) == 2:
        return f"{verbs[0]} and {verbs[1]}"
    return ", ".join(verbs[:-1]) + ", and " + verbs[-1]


class Ctx:
    def __init__(self, facts, meta):
        self.facts, self.meta = facts, meta
        self.ev = C.Evidence(meta, facts)
        self.conds, self.key, self.sentences, self.claims, self.notes = [], [], [], [], []

    # --- decisions
    def holds(self, c):
        return C.eval_claim(c, self.facts, self.ev)["ok"]

    def test(self, c, token):
        ok = self.holds(c)
        cond = dict(c, expect=ok)
        if cond not in self.conds:
            self.conds.append(cond)
        self.key.append(f"{token}={int(ok)}")
        return ok

    def fact(self, path, op, value, token):
        cd = {"type": "fact", "path": path, "op": op, "value": value}
        ok = C.eval_conditions([cd], self.facts, self.ev)[0]
        self.conds.append(cd if ok else {"type": "fact", "path": path, "op": NEG[op], "value": value})
        self.key.append(f"{token}={int(ok)}")
        return ok

    def geo(self, token, value):
        self.key.append(f"{token}={value}")
        return value

    # --- text
    def claim(self, c):
        if c not in self.claims:
            if not self.holds(c):
                self.notes.append(f"internal: claim {C.claim_tag(c)} does not hold")
            self.claims.append(c)

    def say(self, sentence, *claims):
        self.sentences.append(sentence)
        for c in claims:
            self.claim(c)

    def need(self, ok, note):
        if not ok:
            self.notes.append(note)

    def result(self):
        if not self.sentences:
            self.notes.append("no template sentence applies")
            self.sentences.append("The robot arm works above the table.")
        text = " ".join(self.sentences)
        return {"action_text": text, "claims": self.claims, "variant_conditions": self.conds,
                "variant_key": "|".join(self.key), "notes": self.notes}

    # --- geometry (body positions from the clip's sidecar / meta["bodies"])
    def pos(self, obj, t):
        c = self.meta["objects"][obj]["center_world"]
        return np.asarray(c[min(len(c) - 1, max(0, int(round(t * FPS))))])

    def bpos(self, name, which):
        if name in self.meta["objects"]:
            return self.pos(name, 0.0 if which == "start" else CLIP_S)
        return np.asarray(self.meta["bodies"][name][which])

    def rel(self, a, b, which):
        d = self.bpos(a, which) - self.bpos(b, which)
        return float(np.linalg.norm(d[:2])), float(d[2])

    def travel(self, obj, t0, t1):
        return float(np.linalg.norm(self.pos(obj, t1)[:2] - self.pos(obj, t0)[:2]))

    def first_hold_end(self, obj):
        g = self.facts["objects"][obj]["grasp_s"] or self.facts["objects"][obj]["touch_s"]
        return g[0][1] if g else CLIP_S

    def moved_cm(self, obj):
        return self.facts["objects"][obj]["moved_cm"]


NEG = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def head(x):
    return "The robot arm is still at first, then " if x.test(cl("still_at_start", "robot"), "still") \
        else "The robot arm "


def pushed(x, obj, np_):
    """A cube or the tripod that is pushed: >= 2 cm 'moves a little' (< 5 cm) or 'slides along the table'."""
    if x.test(cl("moves", obj), f"moves_{obj}"):
        if x.fact(f"objects.{obj}.moved_cm", "<", 5.0, f"lt5_{obj}"):
            x.say(f"{np_} moves a little.", cl("moves", obj))
        else:
            x.say(f"{np_} slides along the table.", cl("moves", obj))


def ending(x, obj, target, target_np, after_far=False, allow_release_above=True, dz_rest=None):
    """Verb phrase (template with {x}) and claims for how a carried cube ends relative to its target cube.
    - "lowers ... onto" (lower_onto) needs the centers within 3 cm horizontally (v3 review: Stack d1 demo_333 ends
      touching the side of the green cube). "places ... on top of" is not used for cubes: in the reviewed clips that
      pass place_on the cube still tilts and settles in the last half second (Stack d0 demos 39, 230, 432).
    - A cube that ends 0-3 cm above the target cannot be told from a resting one in either camera (v3 review: every
      'just above' clip looked touching), so it is described as "brings ... down to the top of" (moves).
    - "moves ... to" for a cube that ends against the target's side or edge (centers 3-8 cm apart)."""
    xy, dz = x.rel(obj, target, "end")
    over = x.geo("over_target", xy < 0.03)
    if over and x.test(cl("lower_onto", obj, target), "lower_onto"):
        vp = f"lowers {{x}} onto {target_np}"
        cs = [cl("lower_onto", obj, target)]
        if x.test(cl("held_at_end", obj), "held_end"):
            vp += ", still holding it"
            cs.append(cl("held_at_end", obj))
        return vp, cs
    gap = dz - dz_rest if dz_rest is not None else None
    above = x.geo("just_above", bool(gap is not None and over and -0.002 <= gap < 0.03))
    if not x.test(cl("moves", obj), "moves"):
        return None, []
    if above:
        if allow_release_above and x.test(cl("release", obj), "release"):
            return f"brings {{x}} down to the top of {target_np} and lets go of it", [cl("moves", obj),
                                                                                      cl("release", obj)]
        return f"brings {{x}} down to the top of {target_np}", [cl("moves", obj)]
    if x.geo("near", xy < 0.08):
        return f"moves {{x}} to {target_np}", [cl("moves", obj)]
    return None, []


def handled(x, obj, new_np, it_np, end_vp=None, end_claims=(), far_vp=None, lift=True, release=False,
            held_end=False):
    """Sentences for one handled object: 'already holds' (held_at_start) or 'grasps' (grasp), then lifts / carries /
    the ending phrase / lets go / still holding. Returns False if the object is not grasped in the clip."""
    h0 = x.test(cl("held_at_start", obj), "held0")
    if not h0 and not x.test(cl("grasp", obj), "grasp"):
        return False
    verbs = []
    if lift and x.test(cl("lift", obj), "lift"):
        verbs.append(("lifts {x}", [cl("lift", obj)]))
    if far_vp:
        verbs.append((far_vp, [cl("moves", obj)]))
    if end_vp:
        verbs.append((end_vp, list(end_claims)))
    if release and x.test(cl("release", obj), "release"):
        verbs.append(("lets go of {x}", [cl("release", obj)]))
    elif held_end and verbs and x.test(cl("held_at_end", obj), "held_end"):
        v, cs = verbs[-1]  # ", still holding it" closes the last verb phrase
        verbs[-1] = (v + ", still holding it", cs + [cl("held_at_end", obj)])
    if h0:
        x.say(f"The robot arm already holds {new_np}.", cl("held_at_start", obj))
        if verbs:
            texts = [v.format(x=it_np if k == 0 else "it") for k, (v, _) in enumerate(verbs)]
            x.say("It " + join(texts) + ".", *[c for _, cs in verbs for c in cs])
    else:
        texts = [f"grasps {new_np}"] + [v.format(x="it") for v, _ in verbs]
        x.say(head(x) + join(texts) + ".", cl("grasp", obj), *[c for _, cs in verbs for c in cs])
    return True


# ----------------------------------------------------------------------------------------------- Stack
def stack(facts, meta):
    """cubeA small red 4 cm, cubeB larger green 5 cm."""
    x = Ctx(facts, meta)
    A, B = "cubeA_main", "cubeB_main"
    vp, cs = ending(x, A, B, "the larger green cube", dz_rest=0.045)
    x.need(vp is not None, "red cube neither on, onto nor just above the green cube at the end")
    if not handled(x, A, "the small red cube", "the red cube", vp, cs):
        x.say("A small red cube and a larger green cube lie on the table.")
    pushed(x, B, "The larger green cube")
    return x.result()


def stack_three(facts, meta):
    """cubeA small red, cubeB larger green, cubeC small blue; A already on B, the robot stacks C on A."""
    x = Ctx(facts, meta)
    A, B, Cc = "cubeA_main", "cubeB_main", "cubeC_main"
    if x.test(cl("on", A, B), "a_on_b"):
        x.say("A small red cube already sits on top of a larger green cube.", cl("on", A, B))
    else:
        x.notes.append("red cube not on the green cube at the first frame")
    vp, cs = ending(x, Cc, A, "the red cube", dz_rest=0.04)
    x.need(vp is not None, "blue cube neither on, onto nor just above the red cube at the end")
    if not handled(x, Cc, "a small blue cube", "the blue cube", vp, cs):
        x.say("A small blue cube lies on the table.")
    if x.test(cl("moves", A), "moves_A") and x.test(cl("moves", B), "moves_B"):
        x.say("The red and green cubes move a little together.", cl("moves", A), cl("moves", B))
    else:
        pushed(x, A, "The red cube")
        pushed(x, B, "The larger green cube")
    return x.result()


# ----------------------------------------------------------------------------------------------- Square
def square(facts, meta):
    """SquareNut_main brown square nut with a handle; peg1 brown square peg; peg2 gray round peg (fixed). The nut ends
    on the table around the peg (checked geometrically; claim lower_onto(nut -> table))."""
    x = Ctx(facts, meta)
    N = "SquareNut_main"
    xy, dz = x.rel(N, "peg1", "end")
    around = x.geo("around_peg", xy < 0.02 and -0.04 < dz < 0.0)
    x.need(around, "nut not around the square peg at the end")
    far = x.geo("far", x.travel(N, 0.0, x.first_hold_end(N)) > FAR_M)
    end_vp, end_cs = None, []
    if around and x.test(cl("lower_onto", N, "table"), "lower_onto"):
        end_vp = "lowers {x} so that the peg goes through its hole" if far else \
            "lowers {x} over the brown square peg so that the peg goes through its hole"
        end_cs = [cl("lower_onto", N, "table")]
    ok = handled(x, N, "a brown square nut with a handle", "the nut", end_vp, end_cs,
                 far_vp="carries {x} to the brown square peg" if far else None, release=True, held_end=True)
    if not ok:
        x.say("A brown square nut with a handle lies on the table.")
    x.say("A gray round peg stands nearby.")
    return x.result()


# ----------------------------------------------------------------------------------------------- Three Piece Assembly
def three_piece_assembly(facts, meta):
    """base_root red base; piece_1_root red block in the middle of the base (touches the table through the base's
    hole); piece_2_root red piece that goes on top (ends touching the block or the base)."""
    x = Ctx(facts, meta)
    B, P1, P2 = "base_root", "piece_1_root", "piece_2_root"
    xy, dz = x.rel(P1, B, "start")
    if x.geo("p1_in_base", xy < 0.015 and abs(dz - 0.032) < 0.01) and x.test(cl("on", P1, "table"), "p1_on"):
        x.say("A red block already sits in the middle of a red base on the table.", cl("on", P1, "table"))
    else:
        x.notes.append("first block not in the base at the first frame")
    far = x.geo("far", x.travel(P2, 0.0, x.first_hold_end(P2)) > FAR_M)
    end_vp, end_cs = None, []
    # the wording names the body that the claim measures (spot check of demo 439: target base, text said block)
    for tgt, tok, where in ((P1, "on_block", "the block in the base"), (B, "on_base", "the base, over the block")):
        if x.test(cl("place_on", P2, tgt), "place_" + tok):
            end_vp, end_cs = f"sets {{x}} down on {where}", [cl("place_on", P2, tgt)]
            break
        if x.test(cl("lower_onto", P2, tgt), "lower_" + tok):
            end_vp, end_cs = f"lowers {{x}} onto {where}", [cl("lower_onto", P2, tgt)]
            break
    x.need(end_vp is not None, "second piece not on the block or base at the end")
    if not handled(x, P2, "a second red piece", "the piece", end_vp, end_cs,
                   far_vp="carries {x} over the base" if far else None, release=True, held_end=True):
        x.say("A second red piece lies on the table.")
    return x.result()


# ----------------------------------------------------------------------------------------------- Coffee
def _coffee(x, machine_np):
    P, M, LID, LIDB = "coffee_pod_main", "coffee_machine_root", "coffee_machine_lid_main_joint0", \
        "coffee_machine_lid_main"
    h0 = x.test(cl("held_at_start", P), "held0")
    x.need(h0, "pod not held at the first frame")
    ins = x.test(cl("insert", P, HOLDER), "in_holder")
    x.need(ins, "pod not in the holder at the end")
    rel = x.test(cl("release", P), "release")
    if h0:
        far = x.geo("far", x.travel(P, 0.0, x.first_hold_end(P)) > FAR_M)
        x.say(f"The robot arm already holds a small white coffee pod {'near' if far else 'just above'} the red pod "
              f"holder of {machine_np}.", cl("held_at_start", P))
        verbs = []
        if ins:
            verbs = [("carries the pod to the holder", cl("moves", P)), ("lowers it in", cl("insert", P, HOLDER))] \
                if far else [("lowers the pod into the holder", cl("insert", P, HOLDER))]
        if rel:
            verbs.append(("lets go of it", cl("release", P)))
        elif x.test(cl("held_at_end", P), "held_end"):
            verbs.append(("still holding it", cl("held_at_end", P)))
        if verbs:
            x.say("It " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    elif x.test(cl("grasp", P), "grasp"):
        verbs = [("grasps a small white coffee pod", cl("grasp", P))]
        if ins:
            verbs.append((f"puts it into the red pod holder of {machine_np}", cl("insert", P, HOLDER)))
        x.say(head(x) + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    # lid: closed = lower limit of the hinge
    closed = x.test(cl("close", LIDB, LID, "lo"), "lid_close")
    closing = (not closed) and x.test(cl("closing", LIDB, LID, "lo"), "lid_closing")
    x.need(closed or closing, "lid does not move toward closed")
    if closed or closing:
        lid_c = cl("close", LIDB, LID, "lo") if closed else cl("closing", LIDB, LID, "lo")
        # the checker counts the lid as closed up to 0.105 rad (5 % of its range); viewing shows a visible gap on the
        # pod from about 0.05 rad (v3 review: coffee demo_504 at 0.077, coffee_preparation demo_153 at 0.058), so
        # between 0.04 rad and the checker's tolerance (v3.1: 0.05 rad) the text only says that the lid swings
        # down over the holder; beyond the tolerance the claim is closing ('almost closed')
        flat = closed and x.fact(f"articulations.{LID}.end", "<=", 0.04, "lid_flat")
        lid_vp = ("swings down and closes over the holder" if flat else "swings down over the holder") if closed \
            else "swings down and is almost closed on the top of the pod"
        if x.test(cl("touch", M), "touch_machine") and x.sentences and x.sentences[-1].startswith("It "):
            x.sentences[-1] = x.sentences[-1][:-1] + f", then pushes the open gray lid, which {lid_vp}."
            x.claim(cl("touch", M))
            x.claim(lid_c)
        else:
            x.say(f"Then the open gray lid {lid_vp}.", lid_c)


def coffee(facts, meta):
    x = Ctx(facts, meta)
    _coffee(x, "a black coffee machine")
    return x.result()


def coffee_preparation(facts, meta):
    x = Ctx(facts, meta)
    mug, drawer, joint = "mug_main", "CabinetObject_drawer_link", "CabinetObject_goal_slidey"
    mug_on = x.test(cl("on", mug, "coffee_machine_base_main"), "mug_on") and x.test(cl("still", mug), "mug_still")
    dr_open = x.fact(f"articulations.{joint}.start", "<", -0.05, "drawer_open") and \
        x.test(cl("still", drawer, joint), "drawer_still")
    x.need(mug_on and dr_open, "mug or drawer not as expected")
    ctx = []
    if mug_on:
        ctx.append("A beige mug stands on the base of a black coffee machine")
    if dr_open:
        ctx.append(("a" if ctx else "A") + " red cabinet with an open drawer stands near the machine")
    if len(ctx) == 2:
        ctx[0] += ","
    if ctx:
        x.say(join(ctx) + ".", *([cl("on", mug, "coffee_machine_base_main"), cl("still", mug)] if mug_on else []),
              *([cl("still", drawer, joint)] if dr_open else []))
    _coffee(x, "the machine" if mug_on else "a black coffee machine")
    return x.result()


# ----------------------------------------------------------------------------------------------- drawer tasks
def _drawer(facts, meta, obj, new_np, it_np, drawer, joint, far_m):
    x = Ctx(facts, meta)
    h0 = x.test(cl("held_at_start", obj), "held0")
    # in the gripper at the first frame but the two-finger grasp starts a few frames later: "holds" (claim grasp)
    t0 = (not h0) and x.test(cl("grasp", obj), "grasp") and \
        x.fact(f"objects.{obj}.grasp_s.0.0", "<=", 0.2, "grasp_by_0.2s")  # v3 review: hammer demos 439, 702
    ins = x.test(cl("in", obj, drawer), "in_drawer")
    rel = x.test(cl("release", obj), "release")
    closed = x.test(cl("close", drawer, joint, "hi"), "close")
    closing = (not closed) and x.test(cl("closing", drawer, joint, "hi"), "closing")
    x.need((h0 or t0) and ins and rel and (closed or closing), f"{it_np}: held0 {h0}, in drawer {ins}, release "
                                                               f"{rel}, drawer close {closed} / closing {closing}")
    push = None
    if closed:
        push = ("pushes the drawer closed", cl("close", drawer, joint, "hi"))
    elif closing:
        push = ("pushes the drawer almost closed", cl("closing", drawer, joint, "hi"))
    in_start = x.geo("in_drawer_at_start", drawer in facts["objects"][obj]["start_supports"])
    if h0 or t0:
        far = x.geo("far", x.travel(obj, 0.0, x.first_hold_end(obj)) > far_m)
        x.say(f"The robot arm {'already holds' if h0 else 'holds'} {new_np} {'next to' if far else 'above'} the open "
              f"drawer of a red cabinet.", cl("held_at_start", obj) if h0 else cl("grasp", obj))
        verbs = []
        if t0 and x.test(cl("lift", obj), "lift"):  # starts on the table between the fingers
            verbs.append((f"lifts {it_np}", cl("lift", obj)))
        if ins:
            ref = "it" if verbs else it_np
            verbs += [(f"carries {ref} over the drawer", cl("moves", obj)), ("lowers it in", cl("in", obj, drawer))] \
                if far else [(f"lowers {ref} into the drawer", cl("in", obj, drawer))]
        if rel:
            verbs.append(("lets go of it", cl("release", obj)))
        if push:
            verbs.append(push)
        if verbs:
            x.say("It " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    elif in_start and ins:
        # already in the drawer at the first frame (v2 review of mug_cleanup demos 767, 789); the claim 'on' fails
        # because the drawer link's origin lies above the mug's center, so the claim is 'in' (contact at the end)
        x.say(f"{new_np[0].upper() + new_np[1:]} lies in the open drawer of a red cabinet.", cl("in", obj, drawer))
        if push:
            x.say(head(x) + push[0] + ".", push[1])
    elif x.test(cl("grasp", obj), "grasp"):
        verbs = [(f"grasps {new_np}", cl("grasp", obj))]
        if ins:
            verbs.append(("puts it into the open drawer of a red cabinet", cl("in", obj, drawer)))
        if push:
            verbs.append(push)
        x.say(head(x) + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
    elif push:
        x.say(head(x) + push[0] + ".", push[1])
    return x.result()


def hammer_cleanup(facts, meta):
    return _drawer(facts, meta, "hammer_root", "a small hammer", "the hammer", "CabinetObject_drawer_link",
                   "CabinetObject_goal_slidey", 0.05)


def mug_cleanup(facts, meta):
    # far 7 cm: the mug moves 5.2-5.8 cm sideways while it is only lowered from above the drawer (v2 review)
    return _drawer(facts, meta, "cleanup_object_main", "a beige mug", "the mug", "DrawerObject_drawer_link",
                   "DrawerObject_goal_slidey", 0.07)


# ----------------------------------------------------------------------------------------------- Threading
def threading(facts, meta):
    x = Ctx(facts, meta)
    N, T = "needle_obj_root", "tripod_obj_root"
    h0 = x.test(cl("held_at_start", N), "held0")
    mv = x.test(cl("moves", N), "moves")
    he = x.test(cl("held_at_end", N), "held_end")
    x.need(h0 and mv, "needle not held at the start or not moved")
    if h0 and mv:
        approach = float(np.linalg.norm(x.pos(N, 0) - x.pos(T, 0)) - np.linalg.norm(x.pos(N, CLIP_S) - x.pos(T, CLIP_S)))
        tail = ", still holding it" if he else ""
        cs = [cl("moves", N)] + ([cl("held_at_end", N)] if he else [])
        if x.geo("approach", approach > 0.08):
            x.say("The robot arm already holds a thin dark wooden needle above the table.", cl("held_at_start", N))
            x.say("It carries the needle to a small light wooden tripod and pushes the end of the needle through the "
                  f"small ring at the top of the tripod{tail}.", *cs)
        else:
            x.say("The robot arm already holds a thin dark wooden needle next to a small light wooden tripod.",
                  cl("held_at_start", N))
            x.say("It slowly moves the needle and pushes the end of the needle through the small ring at the top of "
                  f"the tripod{tail}.", *cs)
    pushed(x, T, "The tripod")
    return x.result()


# ----------------------------------------------------------------------------------------------- Kitchen
def kitchen(facts, meta):
    """Pot with bread, red mat (no geoms: 'on the mat' is geometric, claims use the table), black switch (press)."""
    x = Ctx(facts, meta)
    P, Br, S, J, MAT = "PotObject_root", "cube_bread_main", "Button1_switch", "Button1_hinge", "ServingRegionRed_main"
    bread = x.test(cl("in", Br, P), "bread_in")
    wb = " with a piece of bread inside" if bread else ""
    inside = [cl("in", Br, P)] if bread else []
    on_mat_end = x.geo("mat_end", x.rel(P, MAT, "end")[0] < 0.05)
    presses = x.test(cl("press", S, J), "press")
    x.need(on_mat_end and presses, "pot not on the mat at the end or switch not pressed")
    tc = facts["objects"][P]["touch_s"]
    early = x.geo("handled", bool(tc) and tc[0][0] <= 1.5)
    # pot already (mostly) on the mat at the first frame: it ends near the mat's center, so a start-to-end travel
    # below 7 cm means at least about half of its base is on the mat (v3 review round 2: demos with 3.5-6.4 cm look
    # "on the mat", demos with >= 8 cm look "mostly off it"). Only the claims that the text needs are tested here,
    # so that clips with the same text share one variant.
    small = x.geo("on_mat_at_start", x.travel(P, 0.0, CLIP_S) < 0.07)
    if early and small:
        moved = x.test(cl("moves", P), "moves")
        rel = x.test(cl("release", P), "release")
        x.say(f"A gray pot{wb} is already on a red mat.", *inside)
        verbs = [("pushes the pot a little further onto the mat", cl("moves", P))] if moved else []
        if rel:
            verbs.append(("lets go of it", cl("release", P)))
        if verbs:
            x.say("The robot arm " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
        if presses:
            x.say(("Then it" if verbs else "The robot arm") + " reaches a black switch beside a black stove and "
                  "presses it.", cl("press", S, J))
        return x.result()
    h0 = x.test(cl("held_at_start", P), "held0")
    moved = x.test(cl("moves", P), "moves")
    rel = x.test(cl("release", P), "release")
    if h0 or (moved and early):
        far = x.geo("far", x.travel(P, 0.0, CLIP_S) > FAR_M)
        set_c = None
        if on_mat_end:
            if x.test(cl("place_on", P, "table"), "place_on"):
                set_c = cl("place_on", P, "table")
            elif x.test(cl("lower_onto", P, "table"), "lower_onto"):
                set_c = cl("lower_onto", P, "table")
        if h0:
            x.say(f"The robot arm already holds a gray pot{wb}.", cl("held_at_start", P), *inside)
            verbs = []
            if far and moved:
                verbs.append(("carries the pot to a red mat", cl("moves", P)))
                if set_c:
                    verbs.append(("sets it down there" if set_c["type"] == "place_on" else "lowers it onto the mat",
                                  set_c))
            elif set_c:
                verbs.append(("sets the pot down on a red mat" if set_c["type"] == "place_on" else
                              "lowers the pot onto a red mat", set_c))
            if rel:
                verbs.append(("lets go of it", cl("release", P)))
            if verbs:
                x.say("It " + join([v for v, _ in verbs]) + ".", *[c for _, c in verbs])
        else:
            verbs = [(f"moves a gray pot{wb} to a red mat", cl("moves", P))]
            if rel:
                verbs.append(("lets go of it", cl("release", P)))
            x.say("The robot arm " + join([v for v, _ in verbs]) + ".", *inside, *[c for _, c in verbs])
        if presses:
            x.say("Then it reaches a black switch beside a black stove and presses it.", cl("press", S, J))
    else:
        if x.geo("mat_start", x.rel(P, MAT, "start")[0] < 0.05) and x.test(cl("on", P, "table"), "pot_on"):
            x.say(f"A gray pot{wb} stands on a red mat.", cl("on", P, "table"), *inside)
        if presses:
            x.say(head(x) + "reaches a black switch beside a black stove and presses it.", cl("press", S, J))
    return x.result()


TEMPLATES = {"stack": stack, "stack_three": stack_three, "square": square,
             "three_piece_assembly": three_piece_assembly, "coffee": coffee, "coffee_preparation": coffee_preparation,
             "hammer_cleanup": hammer_cleanup, "mug_cleanup": mug_cleanup, "threading": threading, "kitchen": kitchen}


def variant_id(task, out):
    """Exact variant: same action text, claims and conditions <=> same id."""
    s = json.dumps([out["action_text"], C.canon_claims(out["claims"]), C.canon(out["variant_conditions"])])
    return f"{task}/" + hashlib.sha1(s.encode()).hexdigest()[:10]
