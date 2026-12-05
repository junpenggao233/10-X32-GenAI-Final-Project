# check_dataset version 3.1: changes from version 3

One change, in the checker only (manifests, reviews, clips and prompts are unchanged). The v3 files
(`../v3/`, `~/sim_video/data/simclip_v3/`) are not modified; v3.1 is a copy in `v3_1/` and
`~/sim_video/data/simclip_v3_1/`.

## 1. Change
`close` / `open` are complete when the joint value q_end in the LAST frame satisfies |q_end − L| ≤ tol, with
L the declared limit (range end "lo" or "hi") and

    tol = min(0.05 · (range[1] − range[0]), c_type),   c_slide = 0.01 m,   c_hinge = 0.05 rad.

v3 used tol = 0.05 · (range[1] − range[0]) alone. For the MimicGen drawers (slide joints, range [−1, 0] m) this
was 5 cm, so a drawer 3 cm from its stop counted as closed. `closing` / `opening` use the same tol (they need
"not complete"), so they follow automatically.

| Joint | Range | v3 tol | v3.1 tol |
| --- | --- | --- | --- |
| MimicGen drawer (slide) | [−1, 0] m | 0.05 m | 0.01 m |
| LIBERO drawer (slide) | [−0.16, 0.01] m | 0.0085 m | 0.0085 m (unchanged) |
| MimicGen coffee lid (hinge) | [0, 2.0944] rad | 0.1047 rad | 0.05 rad |

Code: `JOINT_LIMIT_ABS = {"slide": 0.01, "hinge": 0.05}`, new `joint_limit_tol(rng, jtype)`, `joint_complete(v, rng,
limit, jtype)`; `CHECKER_VERSION = "check_dataset v3.1"`; `JOINT_LIMIT_ABS` is listed in the report thresholds.
`PIPELINE_GUIDE_v3.md` (copy) has the new rule in its wording table.

## 2. Test
`tests/test_v3.py::test_joint_limit_tolerance_v3_1`: tol values for the three joint kinds and a small hinge range;
the C04 drawer (9.8 mm from the stop) stays complete; the same drawer motion shifted to end 3 cm from the stop is
`closing`, not `close` (it was complete under v3); 8 mm from the stop is `close`; the C03 lid ends at 0.028 rad
(complete) and, shifted to 0.08 rad, is `closing`; the LIBERO drawer at 8.3 mm from its limit stays complete.
Results: 32/32 locally (Python 3.13) and with Python 3.12 and FFmpeg 9.0.2.

## 3. Effect on train_v1 (2026-11-19)
Every `open/close/opening/closing` claim and variant condition of the 4,204 manifest lines was evaluated with v3 and
v3.1 on the same per-frame evidence (`~/sim_video/data/train_v1_assembly/impact_v3_1.py`, result `impact_v3_1.json`).

- 48 clips (24 episodes, all `mimicgen_other`) change from complete `close` to not complete (would be "closing"):
  coffee 8 and coffee_preparation 12 (lid ends 0.054–0.078 rad from its stop), hammer_cleanup 4 and mug_cleanup 24
  (drawer ends 1.04–1.49 cm from its stop, most still moving at 0.02–0.19 m/s in the last frame).
  No LIBERO, Stack or ALOHA clip changes; no `open` claim changes.
- Prompts were not reworded (lead instruction), so the 48 clips fail their `close` claim and variant condition.
- Three template reviews list some of these clips as reviewed clips (`reviews_mimicgen.jsonl` lines 4, 14, 15:
  coffee_preparation/15de9beba2, mug_cleanup/58ad95c655, mug_cleanup/e168452bae), so they are no longer valid and the
  other 60 clips of those variants (2 coffee_preparation, 58 mug_cleanup) are `needs_review`.
- Combined check (all three manifests and review files): mimicgen_other 650 pass, 60 needs_review, 49 fail (48 above
  plus the pilot clip with its failing review); mimicgen_stack 1,051, libero 2,100, aloha_scripted 252 and aloha_human
  42 all pass.

The 48 clip ids are listed in `../train_v1_export/closed_to_closing_ids.txt`.
