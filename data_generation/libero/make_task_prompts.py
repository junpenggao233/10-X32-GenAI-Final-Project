"""Per-task action text and structured claims for the selected LIBERO tasks (training and holdout).

Reads ~/sim_video/data/libero/selection.json and word_fixes.json; writes ~/sim_video/data/libero/task_prompts.json:
{file: {family, instruction_original, instruction_used, action_text, action_text_padded, claims}}.
action_text is used when the clip has <= 0.5 s padding at the start, action_text_padded otherwise
(a "still" claim for the robot is added per clip when padded; see libero_prompts.action_text).

Usage: python make_task_prompts.py
"""
import json
import os

import libero_common as lc
import libero_prompts as lp


def main():
    sel = json.load(open(os.path.join(lc.DATA_ROOT, "selection.json")))
    fixes = lp.load_word_fixes()
    out = {}
    for split in ("train", "holdout"):
        for t in sel[split]:
            used = lp.fix_words(t["instruction"], t["family"], fixes)
            out[t["file"]] = {"split": split, "family": t["family"], "instruction_original": t["instruction"],
                              "instruction_used": used, "action_text": lp.action_text(used, 0.0),
                              "action_text_padded": lp.action_text(used, 1.0), "claims": t["claims"],
                              "relation": lp.task_relation(t["goal"])}
    path = os.path.join(lc.DATA_ROOT, "task_prompts.json")
    json.dump(out, open(path, "w"), indent=1)
    for f, t in sorted(out.items(), key=lambda x: (x[1]["split"], x[1]["family"])):
        changed = " (fixed)" if t["instruction_used"] != t["instruction_original"] else ""
        print(f"{t['split']:7s} {t['family']:18s} {t['action_text']}{changed}")
        print(f"{'':26s} {json.dumps(t['claims'])}")
    print(path)


if __name__ == "__main__":
    main()
