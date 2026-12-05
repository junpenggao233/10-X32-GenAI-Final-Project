"""Action text and structured claims for LIBERO tasks.

action text: the stored language instruction, with colour words fixed where the rendered object has another colour
    (word_fixes.json, filled after looking at frames of each scene family), in present tense with "The robot arm"
    as subject; "The robot arm is still at first, then ..." when the clip starts with > 0.5 s padding.
claims (simclip v2 schema {type, object, target}): from the task's BDDL goal (one predicate per task in the suites
we use) plus the instruction verbs:
    On(obj, target)  -> moves(obj), place_on(obj, target body)
    In(obj, region)  -> moves(obj), in(obj, container body)
    Open/Close(<cabinet>_<level>_region) -> open/close(drawer body <cabinet>_cabinet_<level>, joint <cabinet>_<level>_level)
    Turnon(flat_stove_1) -> turn(flat_stove_1_button, joint flat_stove_1_button)
    "pick up"        -> grasp(obj), lift(obj)
    table regions such as kitchen_table_plate_right_region -> place_on(obj, table body); the relation (right/left/
        front of plate_1_main) is not a v2 claim type: task_relation() keeps it, the visual review confirms it.
Target bodies of regions (cabinet top side, stove cook region, basket/tray/caddy/shelf regions) are resolved from the
end-state contacts of the task's demos (events_stats.py): the body of that fixture the object touches most often.
"""
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
VERBS = {"put": "puts", "pick": "picks", "place": "places", "open": "opens", "close": "closes", "turn": "turns",
         "push": "pushes", "stack": "stacks", "move": "moves", "take": "takes", "lift": "lifts"}
PAD_STILL_S = 0.5
LEVELS = ("top", "middle", "bottom")


# ----------------------------------------------------------------------------------------------- text
def load_word_fixes(path=os.path.join(HERE, "word_fixes.json")):
    return json.load(open(path)) if os.path.exists(path) else {}


def fix_words(instruction, family, fixes):
    """Apply word fixes ('*' for all families, then the family's own), whole words only."""
    out = instruction
    for scope in ("*", family):
        for old, new in fixes.get(scope, {}).items():
            out = re.sub(r"\b" + re.escape(old) + r"\b", new, out)
    return re.sub(r"\s+", " ", out).strip()


def present_tense(instruction):
    words = instruction.strip().rstrip(".").split()
    out = []
    for i, w in enumerate(words):
        if (i == 0 or words[i - 1] == "and") and w.lower() in VERBS:
            w = VERBS[w.lower()]
        out.append(w)
    if out[0] not in VERBS.values():
        raise ValueError(f"instruction does not start with a known verb: {instruction!r}")
    return " ".join(out)


def action_text(instruction_used, pad_start_s):
    act = present_tense(instruction_used)
    if pad_start_s > PAD_STILL_S:
        return f"The robot arm is still at first, then {act}."
    return f"The robot arm {act}."


# ----------------------------------------------------------------------------------------------- claims
def bddl_goal(bddl_path):
    """[(predicate, [args])] of the (:goal (And ...)) block."""
    text = " ".join(open(bddl_path).read().split())
    goal = text[text.index("(:goal"):]
    return [(m.group(1).lower(), m.group(2).split()) for m in re.finditer(r"\((\w+) ([\w ]+?)\)", goal)
            if m.group(1).lower() != "and"]


def fixture_prefix(region):
    """'wooden_cabinet_1_top_side' -> 'wooden_cabinet_1' (name up to the instance number)."""
    m = re.match(r"(.+?_\d+)(_|$)", region)
    if not m:
        raise ValueError(region)
    return m.group(1)


def most_common_partner(obj_body, prefix, demos):
    cnt = collections.Counter()
    for d in demos.values():
        for a, b in d["end_contacts"]:
            if a == obj_body and b.startswith(prefix):
                cnt[b] += 1
            elif b == obj_body and a.startswith(prefix):
                cnt[a] += 1
    return cnt.most_common(1)[0][0] if cnt else None


def claim(t, obj, target=None):
    """One claim in the simclip v2 schema: exactly {"type", "object", "target"}."""
    return {"type": t, "object": obj, "target": target}


def task_relation(goal):
    """Spatial relation of a goal on a table region ('right'/'left'/'front'/'behind' of a reference object), or None.
    Not checkable by the v2 claims (it is kept as information and confirmed in the visual review)."""
    pred, args = goal[0]
    m = re.match(r"(\w+_table)_(\w+?)_(right|left|front|behind)_region$", args[1]) if pred in ("on", "in") else None
    return {"relation": m.group(3), "reference": f"{m.group(2)}_1_main"} if m else None


def task_claims(goal, instruction, demos):
    """Structured claims (simclip v2 schema) for one task. demos: events_stats 'demos' dict (used to resolve region
    targets). Raises if a target cannot be resolved."""
    claims = []
    if len(goal) != 1:
        raise ValueError(f"expected one goal predicate, got {goal}")
    pred, args = goal[0]
    if pred in ("on", "in"):
        obj = f"{args[0]}_main"
        tgt = args[1]
        claims.append(claim("moves", obj))
        m = re.match(r"(\w+_table)_(\w+?)_(right|left|front|behind)_region$", tgt)
        if m:  # placed on the table next to a reference object: the claim is "rests on the table"
            support = most_common_partner(obj, m.group(1), demos) or most_common_partner(obj, "table", demos)
            if support is None:
                raise ValueError(f"no end contact of {obj} with a table in the demos")
            claims.append(claim("place_on", obj, support))
        elif tgt.endswith(("_region", "_side")):
            pre = fixture_prefix(tgt)
            lvl = next((l for l in LEVELS if tgt == f"{pre}_{l}_region"), None)
            if pred == "in" and lvl and "cabinet" in pre:
                target = f"{pre}_cabinet_{lvl}"  # the drawer body
            else:
                target = most_common_partner(obj, pre, demos)
            if target is None:
                raise ValueError(f"no end contact of {obj} with {pre} in the demos")
            claims.append(claim("place_on" if pred == "on" else "in", obj, target))
        else:  # another object
            claims.append(claim("place_on" if pred == "on" else "in", obj, f"{tgt}_main"))
        if re.search(r"\bpick up\b", instruction):
            claims += [claim("grasp", obj), claim("lift", obj)]
    elif pred in ("open", "close"):
        pre = fixture_prefix(args[0])
        lvl = next(l for l in LEVELS if args[0] == f"{pre}_{l}_region")
        claims.append(claim(pred, f"{pre}_cabinet_{lvl}", f"{pre}_{lvl}_level"))  # drawer body, slide joint
    elif pred == "turnon":
        claims.append(claim("turn", f"{args[0]}_button", f"{args[0]}_button"))  # knob body and hinge joint
    else:
        raise ValueError(f"unknown predicate {pred}")
    return claims


def claim_holds(c, d):
    """Does claim c hold over the whole episode d (events_stats record)? Thresholds as in the v1 checker."""
    t = c["type"]
    if t == "moves":
        return d["moved_cm"].get(c["object"], 0) >= 2.0
    if t == "lift":
        return d["lift_cm"].get(c["object"], 0) >= 2.0
    if t == "grasp":
        return c["object"] in d["grasp_s"]
    if t in ("place_on", "in"):
        return [min(c["object"], c["target"]), max(c["object"], c["target"])] in d["end_contacts"]
    if t in ("open", "close", "turn"):
        ch = d["joint_change"].get(c["target"], 0)
        # LIBERO drawer slide joints: opening decreases the joint value (measured -0.16 m), closing increases it
        if t == "open":
            return ch < -0.01
        if t == "close":
            return ch > 0.01
        return abs(ch) > 0.01
    raise ValueError(t)
