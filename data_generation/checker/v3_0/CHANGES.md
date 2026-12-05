# check_dataset version 3: changes from version 2

Source: the second audit `reviews/astra_review_2_v2_samples.md` (H1, H2, M3–M7, lower-priority list). Only the checker
changes. The renderer stays at simclip v2: clips, `ID_first.png` and `ID.json` (sidecar schema 2) are final, and v3
reads the per-frame evidence that `ID.json` already stores. The v1 and v2 files are not modified. Standard library
only (numpy is used for the PNG comparison when installed).

## 1. Audit finding → change

| Finding | Change in v3 |
| --- | --- |
| H1 prose not bound to claims; only `action_text` scanned; directions, handovers, "open gripper" unreviewed; "opened drawers" missed | The FULL prompt is scanned (`scan_prompt`): all inflections, phrases (let go, pick up, hand … over, still at first, already holds, still holding, almost closed), relation items (`appearance`, `camera_view`, `direction`, `vertical`, `scene_layout`, `order`, `actor`, `robot_motion`, `handover`, `open_state`, `initial_state`, `insertion`). "open/opened/closed" count as an adjective only directly after a determiner (the/an/its … + noun) and then give `open_state`. A verb whose object or subject is an arm or gripper ("lowers its open gripper", "the left arm moves back") is `robot_motion` and no object claim covers it. Every item must be covered by a claim type or listed in the new field `unmeasured`; otherwise the entry fails. |
| H1 order of events | "X …, then Y" is checked against event times measured from the per-frame evidence (contact onsets, rise onset, joint motion starts); a reversed order is a hard failure. A "then" with no measured verb on one side must be listed as `order`. |
| H1 reviews not bound to prompt and video | Review records in `reviews.jsonl` (`REVIEW_DOC`). Clip review = `{id, prompt_sha1, video_sha1, …}`, valid only while both hashes match. Template review = `{template_id, template_variant, camera_family, reviewed_clip_ids (≥ 5, every camera of the variant), reviewer, verdict, note, date}`; it covers a clip only if the variant matches, the clip's prompt is exactly a reviewed clip's prompt, its claims, `unmeasured` and `variant_conditions` equal the reviewed clips', and the conditions (stored in the line, evaluated again) hold. `no_state` clips and lines with template warnings (M7) need clip reviews. |
| H2 endpoint claims | New claim types `lower_onto`, `held_at_start`, `held_at_end`, `closing`, `opening`, `still_at_start`; stricter `place_on`, `release`, `close`, `open` (table in `CLAIM_RULES_DOC` and section 2). `on` (support) always needs a review: v2 sidecars store no contact normals. `insert`/`in` stay review-required. |
| M3 FFmpeg 6.1.1 banner | Only the `Input #0` block is parsed (the `Input #0` line and its indented lines). Tested with stored banners of both orders and live with FFmpeg 6.1.1, 7.0.2 and 9.0.2. |
| M4 malformed entries abort | Cross-entry checks use typed keys only; invalid JSON, `null`, `42`, `[]`, list-valued keys each give a failed entry, and the run completes. |
| M5 greedy quota, stale CSVs, 4,200 default | `--allocation alloc.json` (`ALLOCATION_DOC`): exact per-source train counts, optional per-task and per-camera counts, whole episodes, exact search (dynamic programming over episode types with bitsets; 4,000 clips in < 0.1 s). Old CSVs and the old revision are deleted before an export; on any error no CSV and no revision remain. `dataset_revision.json` records the allocation, counts per source/task/camera, unique episodes, sha256 of CSVs, report, manifests, reviews, allocation file and checker. Duplicate video content (same `video_sha1`) fails all entries involved. |
| M6 PNG unchecked; summaries instead of evidence | `ID_first.png` must equal frame 0 decoded from the MP4 (`PNG_DOC`: mean difference < 1 level and ≤ 0.1 % of values off by > 2 levels; the three FFmpeg builds give difference 0, frame 60 differs by 2.35–20.6 levels). `ID.json` must hold 121 finite entries of frames, object positions, view flags, joint values and contacts, plus settings with the policy tolerances and explicit, non-overlapping finger groups. Facts are recomputed from the evidence (motion, positions, view fraction, `touch_s`/`grasp_s`, joint statistics and `move_s`, penetration pairs, supports at the first and last frame). Ranges and the fixed policy (1 mm, 3 mm, 0.01, 5.0 s) are checked. |
| Lower-priority list | Exact sidecar fps (no `limit_denominator`); `--max_penetration_mm` range-checked; `--manifests` is explicit and required (no glob, so backups are never read); finger groups `null` or overlapping fail. |

Not addressed (outside the checker): H3 (training loader with 121 frames and image conditioning), M1 (settled start
rules), M2 (physical plausibility beyond the 10 mm penetration rule), the ALOHA `end_success` timing (the v3 endpoint
claims use the clip's own last frame instead).

## 2. Manifest schema 3
Schema 2 fields plus `template_id`, `template_variant`, `variant_conditions`, `unmeasured`; `schema_version` 3;
`visual_review` is ignored (a v2 "fail" still fails). Helpers: `make_line(root, fields)` builds and checks a line;
`clip_review(line, …)` writes a bound clip review; `check_line(line, meta)` returns `uncovered_items`. See
`PIPELINE_GUIDE_v3.md`.

Endpoint window W = frames 114–120 (the last 0.25 s). `place_on`: touches the target in every frame of W, no gripper
contact at the end, end speed < 2 cm/s, center above the target (fallback if contacts cannot be attributed: height
within 3 mm and speed < 2 cm/s over W). `lower_onto`: touches the target at the end, center above it, ≥ 2 cm
descent. `release`: grasped earlier, no gripper touch in W. `close`/`open` with `limit` lo|hi (lead decision,
2026-11-19): the joint value in the LAST frame is within 5 % of the range of that limit, with no rest window (reaching
the stop counts even while still moving into it), and it was farther than that from the limit at some earlier frame.
`closing`/`opening`: ≥ 0.01 net motion toward the limit and not complete.

## 3. Tests (`tests/test_v3.py`, 31 tests; `tests/sample_v3.py` builds schema-3 lines for the 16 samples)
Every audit failure case is reproduced: the three C02 edits (with a clip review and with a template review), "opened
drawers", "open gripper", handover, directions, `lowers` vs robot motion, stack-as-insert, C01/C04/C08 endpoints,
both FFmpeg banner orders, malformed JSON through the whole run, PNG mismatch, missing sidecar evidence, edited
facts, duplicate video content across splits, the greedy-quota case (sizes 2, 1, 2 → 4), stale CSV removal, and a
4,000-clip allocation. Results: 31/31 locally (Python 3.13, FFmpeg 6.1.1 and 7.0.2) and with (Python
3.12, FFmpeg 9.0.2). The C02 edits: reversed order → fail (place event 4.958 s, lift 2.625 s); green-cube swap and
stack-as-insert → never pass (the review does not cover the changed prompt or the changed claims).

## 4. The 16 sample clips (no review records exist, so nothing can pass)
| Prompts | fail | needs_review |
| --- | --- | --- |
| as written | C01 (gripper still touches, 20.9 cm/s), C02 (cube contact only in the last 2 frames), C08 (still held), C09 (gripper still touches the mug) | other 12: unmeasured items, review claims, `no_state` |
| endpoint wording of the guide (C01, C02: "lowers … onto"; C08: "lowers it onto the table, still holding it"; C09: "lowers it onto the desk") | none | 16 |

C03 (lid at 0.028 rad, at the stop 0.125 s before the end) and C04 (drawer 9.8 mm from the stop, still moving at
0.12 m/s) count as closed under the last-frame joint rule.

## 5. Checks on the real v2 data (read only, 2026-11-19)
- 4,162 rendered `sim_state` sidecars: evidence complete and recomputation in agreement for all; only the several-body
  `coffee_machine_root` (169 clips) cannot be attributed per frame (claims on it use facts or the fallback).
- v2 claims under v3 rules: `place_on` holds in 14/833 Stack, 124/244 other MimicGen, 422/1,136 LIBERO clips
  (`lower_onto` holds for all failures but 2); `close` is complete in 320/338 MimicGen and 138/156 LIBERO clips (the
  others are `closing`), `open` in 52/52 LIBERO clips. (With the earlier 0.25 s joint rest window: 0/338 MimicGen.)
- Order rule on 379 measured "then" clauses of the real prompts: 0 failures (with the coffee holder as a list target).

## 6. Decisions of the lead (2026-11-19)
1. `place_on` keeps the 0.25 s rest window; pipelines say "lowers … onto" when it fails.
2. `close`/`open` are complete when the joint is within the tolerance of its declared limit in the LAST frame (no
   rest window); `closing`/`opening` stay for motion that does not reach the stop.
3. Template reviews stay bound to the exact reviewed prompts.
4. Accepted defaults: `on` always needs a review (no contact normals); insertion stays review-only; LIBERO drawers
   stop at +0.0017 m against a 0.01 m limit (0.2 mm inside the 5 % tolerance); partial-camera episodes allowed;
   ≥ 5 clips per template review; every source with passing train clips must appear in the allocation; verb–object
   binding inside a clause is not parsed (it rests on exact-text reviews plus identical claims per variant).
