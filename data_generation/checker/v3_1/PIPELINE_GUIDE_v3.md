# Pipeline guide: manifest schema 3 for check_dataset v3 (and v3.1)

v3.1 changes only the close/open tolerance (see CHANGES.md); the numbers in section 2 are the v3 counts.

Clips and ID.json stay as they are; only manifest lines change. Build each line with
`check_dataset.make_line(root, fields)` (v3 folder) and write it only if `result["problems"]` is empty.

## 1. What each line adds or changes
- `schema_version` 3 (set by `make_line`). `visual_review` is no longer used; write review records (section 4).
- `template_id`: one per task template, e.g. `mimicgen/stack`, `libero/libero_90/<task>`, `aloha/scripted/insertion`.
- `template_variant`: one exact action text. Every branch that changes a word is its own variant. All clips of a
  variant have the same `claims`, `unmeasured` and `variant_conditions`.
- `variant_conditions`: the branch test of the variant; the checker evaluates it again on the clip's facts. Claim
  conditions `{"type", "object", "target"[, "limit"], "expect": true|false}` or fact conditions
  `{"type": "fact", "path": "pad_start_s", "op": ">", "value": 0.5}`.
- `unmeasured`: the items of the prompt that no claim measures, e.g. `appearance`, `camera_view`, `direction`,
  `vertical`, `actor`, `robot_motion`, `handover`, `open_state`, `order`, or a verb such as `stand`, `reach`; free text
  may follow a colon (`"direction: right of the plate"`). Write every measurable statement as a claim first, then
  copy the rest from `result["uncovered_items"]` of `make_line`.
- `claims`: v3 types (`CLAIM_RULES_DOC`). `open/close/opening/closing` need `"limit": "lo"|"hi"`, the joint range end
  that means open/closed (LIBERO drawers: closed `hi`, open `lo`; MimicGen drawers: closed `hi`; coffee lid: closed
  `lo`). A target can be a list of the bodies of one part (coffee: the three `coffee_machine_pod_holder_*` bodies).

## 2. Wording rules (endpoint window = the last 0.25 s of the clip)
| Text | Claim | Holds if |
| --- | --- | --- |
| places / puts / sets / stacks X on Y | `place_on` | X touches Y during the whole window, no gripper touches X, end speed < 2 cm/s |
| lowers X onto Y | `lower_onto` | X touches Y in the last frame after >= 2 cm of descent; X may still be held |
| ..., still holding it | `held_at_end` | grasped (both fingers) in the last frame |
| already holds X | `held_at_start` | grasped in the first frame |
| lets go of X | `release` (review) | grasped earlier, no gripper touch in the window |
| closes / opens X | `close` / `open` (review) | within tol of `limit` in the LAST frame, tol = min(5 % of the range, 1 cm slide, 0.05 rad hinge) (v3.1; may still be moving into the stop) |
| pushes X almost closed, partly opens X | `closing` / `opening` (review) | moved >= 0.01 toward `limit`, not within tol at the end |
| is still at first, then ... | `still_at_start` (object `robot`) | >= 0.5 s of held state at the start |
| inserts / puts X into Y | `insert` / `in` (review) | X touches Y in the last frame |
| X ..., then Y | (measured) | the checker compares event times; a reversed order fails |

Current v2 manifests, checked with these rules: `place_on` holds in 14 of 833 Stack, 124 of 244 other
MimicGen and 422 of 1,136 LIBERO clips (`lower_onto` holds for all but 2 of the others); `close` is complete in 320 of
338 MimicGen and 138 of 156 LIBERO clips. Expect mostly "lowers ... onto" and "still holding it" wording; "closes"
stays for drawers and lids that reach the stop, "almost closed" for the rest.

## 3. Per pipeline
- **MimicGen**: a line with `template_expected: false` or `template_notes` needs a clip review (template reviews skip
  it). Stack variants: `place_on`, `lower_onto`, and "lets go just above" (`release` needs 0.25 s without touch).
- **LIBERO**: say "puts/places X on Y" only when `place_on` holds; else "... and lowers it onto Y", plus ", still
  holding it" if `held_at_end` holds. Table-region relations ("to the right of the plate") go to `direction`.
- **ALOHA scripted**: transfer: `held_at_end(box)` for "holding"; `handover`, `actor`, `robot_motion`, `direction` in
  `unmeasured`. Insertion: `insert(peg -> socket)`. **ALOHA human**: `no_state`, claims `[]`, conditions `[]`, every
  item in `unmeasured`, one clip review per clip.

## 4. Review records: `reviews.jsonl` next to the manifests
- Template review: `{"scope": "template", "template_id", "template_variant", "camera_family": "all" | <camera>,
  "reviewed_clip_ids": [>= 5 ids, including every camera of the variant], "reviewer", "verdict": "pass" | "fail",
  "note", "date": "YYYY-MM-DD"}`. Watch each listed video completely and check every `unmeasured` item and every
  review claim (joint direction, insertion, release). It covers a clip only if the clip's prompt is exactly the prompt
  of a reviewed clip, its claims, `unmeasured` and conditions are the same, and its conditions hold.
- Clip review: `check_dataset.clip_review(line, reviewer, verdict, note)` gives `{"scope": "clip", "id",
  "prompt_sha1", "video_sha1", ...}`; any change of the prompt or the video makes it invalid.
- Check: `python check_dataset.py --root ROOT --manifests <files> --check-only --out DIR`; fix every `fail`; every
  `needs_review` entry lists what still needs a review record.
