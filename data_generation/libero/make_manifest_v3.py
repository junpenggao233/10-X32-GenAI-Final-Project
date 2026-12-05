"""Rewrite the LIBERO manifest in schema 3 (check_dataset v3) from the final schema-2 manifest. No re-rendering:
videos and ID.json sidecars stay as they are; only the action text (endpoint wording), claims, template fields and
unmeasured items change.

Per clip the variant (one exact action text) is chosen from the measured endpoint (v3 rules, last 0.25 s):
  place tasks (BDDL On/In):  place_on holds        -> the instruction ("puts the bowl on the plate")
                             else lower_onto holds -> "picks up X and lowers it onto Y" (+ ", still holding it"
                                                       if held_at_end); "in" targets: "lowers it into Y"
  drawers (Open/Close):      close/open complete   -> "closes / opens the ... drawer"
                             else                  -> "pushes the ... drawer almost closed" / "partly opens ..."
  stove (Turnon):            "turns on the stove" (turn, review)
  padding > 0.5 s:           "The robot arm is still at first, then ..." (claim still_at_start)
Every branch test is stored in variant_conditions; template_id = libero/<suite>/<task-slug>; template_variant = a
short name of the branch. unmeasured = the union, over the variant's clips (both cameras), of the prompt items no
claim measures (scene words, directions, appearance, ...); the table-region relation of a task is added as free text
("direction: right of the plate").

Usage: python make_manifest_v3.py [--dry]   (writes ~/sim_video/data/train_v1/manifest_libero.jsonl; the schema-2
manifest is kept as ~/sim_video/data/libero/manifest_libero_v2.jsonl)
"""
import argparse
import collections
import importlib.util
import json
import os
import re
import shutil

HOME = os.path.expanduser("~")
TRAIN = os.path.join(HOME, "sim_video/data/train_v1")
DATA = os.path.join(HOME, "sim_video/data/libero")
# checker 3.0: the version that built the released LIBERO manifest (3.1 changes the open/close tolerance)
_spec = importlib.util.spec_from_file_location("cd3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checker", "v3_0", "check_dataset.py"))
cd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cd)

HERE = os.path.dirname(os.path.abspath(__file__))
VERBS3 = {"put": "puts", "pick": "picks", "place": "places", "open": "opens", "close": "closes", "turn": "turns",
          "stack": "stacks"}
LIBERO_DRAWER_LIMIT = {"open": "lo", "close": "hi"}  # LIBERO drawers: closed = range[1] (hi), open = range[0] (lo)
PAD_STILL_S = 0.5


def claim(t, obj, target=None, limit=None):
    c = {"type": t, "object": obj, "target": target}
    if limit:
        c["limit"] = limit
    return c


def cond(c, expect):
    return dict(c, expect=expect)


def present(instr):
    w = instr.strip().rstrip(".").split()
    return " ".join(VERBS3.get(x, x) if (i == 0 or w[i - 1] == "and") else x for i, x in enumerate(w))


def split_instruction(instr_used):
    """(object phrase, preposition, target phrase) for the place tasks, from the (colour-fixed) instruction.
    Patterns: 'put X on/in/... Y', 'stack X on Y', 'pick up X and put/place it in/on/... Y'."""
    m = re.match(r"pick up (the .+?) and (?:put|place) it (.+)$", instr_used)
    if m:
        return m.group(1), m.group(2)
    m = re.match(r"(?:put|stack) (the .+?) ((?:on top of|on|in|to the \w+ of|under) .+)$", instr_used)
    if m:
        return m.group(1), m.group(2)
    raise ValueError(f"cannot split instruction {instr_used!r}")


def build(line, ev):
    """(variant name, action_text, claims, conditions, direction note or None) for one v2 line."""
    lib = line["libero"]
    instr = lib["instruction_used"]
    facts = line["facts"]
    old = line["claims"]
    pad = facts["pad_start_s"] > PAD_STILL_S
    pre_claims, pre_conds, prefix = [], [], ""
    if pad:
        pre_claims = [claim("still_at_start", "robot")]
        pre_conds = [{"type": "fact", "path": "pad_start_s", "op": ">", "value": PAD_STILL_S}]
        prefix = "is still at first, then "
    else:
        pre_conds = [{"type": "fact", "path": "pad_start_s", "op": "<=", "value": PAD_STILL_S}]
    vname = ["pad"] if pad else []
    joint = [c for c in old if c["type"] in ("open", "close", "turn")]
    direction = None
    if lib.get("relation"):
        rel = lib["relation"]
        direction = f"direction: {rel['relation']} of the {rel['reference'].replace('_1_main', '').replace('_', ' ')}"
    if joint:
        c = joint[0]
        if c["type"] == "turn":
            text = present(instr)
            claims = [claim("turn", c["object"], c["target"])]
            vname.append("turn")
            conds = []
        else:
            lim = LIBERO_DRAWER_LIMIT[c["type"]]
            full = claim(c["type"], c["object"], c["target"], lim)
            done = cd.eval_claim(full, facts, ev)["ok"]
            drawer = re.match(r"(?:open|close) (the .+)$", instr).group(1)
            if done:
                text = present(instr)
                claims = [full]
                vname.append(f"{c['type']}_complete")
            else:
                prog = {"open": "opening", "close": "closing"}[c["type"]]
                claims = [claim(prog, c["object"], c["target"], lim)]
                text = f"partly opens {drawer}" if c["type"] == "open" else f"pushes {drawer} almost closed"
                vname.append(f"{prog}")
            conds = [cond(full, done)]
        return "_".join(vname), f"The robot arm {prefix}{text}.", pre_claims + claims, pre_conds + conds, direction
    # place tasks
    obj = next(c["object"] for c in old if c["type"] == "moves")
    rel_c = next(c for c in old if c["type"] in ("place_on", "in"))
    tgt = rel_c["target"]
    pick = any(c["type"] == "lift" for c in old)
    obj_np, rest = split_instruction(instr)
    base = [claim("moves", obj)] + ([claim("grasp", obj), claim("lift", obj)] if pick else [])
    held = cd.eval_claim(claim("held_at_end", obj), facts, ev)["ok"]
    if rel_c["type"] == "place_on":
        ok_place = cd.eval_claim(claim("place_on", obj, tgt), facts, ev)["ok"]
        conds = [cond(claim("place_on", obj, tgt), ok_place)]
        if ok_place:
            claims = base + [claim("place_on", obj, tgt)]
            text = present(instr)
            vname.append("place_on")
        else:
            lower = claim("lower_onto", obj, tgt)
            if not cd.eval_claim(lower, facts, ev)["ok"]:
                raise ValueError(f"{line['id']}: neither place_on nor lower_onto holds")
            onto = target_phrase(rest, lib, tgt)
            grasped = cd.eval_claim(claim("grasp", obj), facts, ev)["ok"]
            conds.append(cond(claim("grasp", obj), grasped))
            if grasped:
                claims = [claim("moves", obj), claim("grasp", obj), claim("lift", obj), lower]
                text = f"picks up {obj_np} and lowers it {onto}"
                vname.append("lower_onto")
            else:  # no two-finger grasp measured: do not say "picks up"
                claims = [claim("moves", obj), claim("lift", obj), lower]
                text = f"lifts {obj_np} and lowers it {onto}"
                vname.append("lower_onto_nograsp")
            conds.append(cond(claim("held_at_end", obj), held))
            if held:
                claims.append(claim("held_at_end", obj))
                text += ", still holding it"
                vname.append("held")
    else:  # in (containers, drawers, compartments, shelf): contact at the end (needs review)
        claims = base + [claim("in", obj, tgt)]
        conds = [cond(claim("held_at_end", obj), held)]
        if held:
            if not pick:
                claims = [claim("moves", obj), claim("grasp", obj), claim("lift", obj), claim("in", obj, tgt)]
            claims.append(claim("held_at_end", obj))
            if rest.startswith("in "):  # top-loaded containers: tray, basket, drawer, caddy compartment
                text = f"picks up {obj_np} and lowers it {re.sub(r'^in ', 'into ', rest)}, still holding it"
            else:  # e.g. "under the cabinet shelf": the book is pushed in sideways, so no "lowers"
                text = f"picks up {obj_np} and puts it {rest}, still holding it"
            vname.append("in_held")
        else:
            text = present(instr)
            vname.append("in")
    return "_".join(vname), f"The robot arm {prefix}{text}.", pre_claims + claims, pre_conds + conds, direction


def target_phrase(rest, lib, tgt):
    """'onto the plate' / 'onto the table to the right of the plate' / 'onto the cabinet' ... for lower_onto."""
    if lib.get("relation"):  # placed on the table (or desk) next to a reference object
        surface = "the desk" if lib["family"].startswith("STUDY") else "the table"
        return f"onto {surface} {rest}"
    m = re.match(r"(?:on top of|on) (.+)$", rest)
    if not m:
        raise ValueError(f"no 'on' target in {rest!r}")
    return f"onto {m.group(1)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    src = os.path.join(DATA, "manifest_libero_v2.jsonl")
    if not os.path.exists(src):
        shutil.copy2(os.path.join(TRAIN, "manifest_libero.jsonl"), src)
    v2 = [json.loads(l) for l in open(src)]
    scene_fix = json.load(open(os.path.join(HERE, "scene_texts.json")))
    rows = []
    for line in v2:
        meta = json.load(open(os.path.join(TRAIN, os.path.splitext(line["video"])[0] + ".json")))
        ev = cd.Evidence(meta, line["facts"])
        vname, action, claims, conds, direction = build(line, ev)
        lib = line["libero"]
        scene = scene_fix[f"{lib['family']}|{line['camera']}"]
        fields = {k: line[k] for k in ("id", "video", "source", "task", "episode_key", "split", "camera",
                                       "evidence_type", "prompt_made_by")}
        fields.update(scene_text=scene, action_text=action, claims=claims, variant_conditions=conds,
                      template_id=f"libero/{line['task']}", template_variant=vname, unmeasured=[],
                      libero=lib, instruction_original=line["instruction_original"])
        rows.append((fields, direction))
    # pass 1: uncovered items per clip -> union per variant
    union = collections.defaultdict(set)
    first = []
    for fields, direction in rows:
        ln, r = cd.make_line(TRAIN, fields)
        first.append((ln, r))
        union[(fields["template_id"], fields["template_variant"])] |= set(r["uncovered_items"])
    # pass 2: final lines
    out, probs, review_kinds = [], collections.Counter(), collections.Counter()
    for (fields, direction), _ in zip(rows, first):
        items = sorted(union[(fields["template_id"], fields["template_variant"])])
        um = [direction if (it == "direction" and direction) else it for it in items]
        fields["unmeasured"] = um
        ln, r = cd.make_line(TRAIN, fields)
        for pr in r["problems"]:
            probs[re.sub(r"[-+]?\d+\.\d+", "#", pr)[:160]] += 1
        for rn in r["review_needs"]:
            review_kinds[rn.split(":")[0][:60]] += 1
        if not r["problems"]:
            out.append(ln)
    print(f"{len(out)} of {len(rows)} lines without problems; variants {len(union)}; "
          f"distinct prompts {len({l['prompt'] for l in out})}")
    for k, v in probs.most_common(15):
        print("  problem", v, k)
    for k, v in review_kinds.most_common(10):
        print("  review need", v, k)
    vc = collections.Counter((l["template_id"].split("/", 2)[2][:50], l["template_variant"]) for l in out)
    json.dump({f"{t}|{v}": n for (t, v), n in sorted(vc.items())}, open(os.path.join(DATA, "v3_variants.json"), "w"),
              indent=0)
    if not a.dry:
        if len(out) != len(rows):
            raise SystemExit("not writing: some lines have problems")
        path = os.path.join(TRAIN, "manifest_libero.jsonl")
        with open(path + ".tmp", "w") as fh:
            for l in out:
                fh.write(json.dumps(l) + "\n")
        os.replace(path + ".tmp", path)
        print("wrote", path)


if __name__ == "__main__":
    main()
