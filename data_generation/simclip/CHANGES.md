# simclip / check_dataset version 2: changes from version 1

Source of the changes: the audit `reviews/astra_review_1_plan_code.md` (IDs H1–H7, M1–M6, L1–L3 below) and the
coordinator's additions from the MimicGen pilot. The version-1 files are not modified.

## Kept from version 1 (verified)

- Video: H.264, yuv420p, crf 18, 24 fps, 832 × 480, exactly 121 frames, frame 0 = conditioning image.
  Without the settled start (`settle_start=False`) the v2 renders of the four v1 test clips are byte-identical
  to the v1 renders.
- Clip window ends at `end_s` (default: last state); padding at the start; no end freeze. Change: the padding
  state is now the first SETTLED state (see below); with `settle_start=False` it is the first state, as in v1.
  Clips that need no padding are byte-identical to v1 (Coffee, Hammer Cleanup, Kitchen test clips).
- Slerp for free/ball quaternions; asset-path rule `(local, next-folder)` with the missing-file error; look-at
  cameras; geom group 0 hidden by default; outputs `ID.mp4`, `ID_first.png`, `ID_sheet.png` (8 frames), `ID.json`.
- `render_clip(...)` keeps its positional and keyword arguments; all new arguments are optional.
  `manifest_line(...)` (v1 schema) is kept so old imports work, but the v2 checker rejects its lines.

## simclip.py

| Change | Audit |
| --- | --- |
| A contact counts as touching only if its signed distance `dist <= touch_tol_m` (default 0.001 m). Other entries of `data.contact` (candidates inside the geom margin) are ignored. | H3 |
| Gripper and robot bodies are matched by name **prefix** (start of the name), never by substring. Defaults (robosuite): `gripper_prefixes=("gripper0_", "robot0_right_hand")`, `robot_prefixes=("robot0_", "gripper0_", "mount0_")`. `drawer_handle` and `coffee_machine_cupppp_cup_handle_root` are no longer grippers. Free roots whose name has a robot/gripper prefix are not objects. | H3 |
| New per-object facts: `touch_s` (≥ 1 gripper body touches), `grasp_s` (≥ 1 touching body on EACH finger of one hand, from `finger_groups`; default robosuite left = `gripper0_leftfinger*`, `gripper0_finger_joint1*`, right = `gripper0_rightfinger*`, `gripper0_finger_joint2*`; a group that matches no gripper body is an error; `finger_groups=None`: ≥ 2 distinct gripper bodies), `rise_cm` (largest rise above an earlier low point), `start_supports` / `end_supports` (every touching body by its own body name and, if it belongs to another free object, also by that object's root name; includes table, pegs, drawer links, lids, fingers), `start_pos_m`, `end_pos_m`, `in_view_frac` (fraction of frames whose center projects inside the image in front of the camera; no occlusion test). v1 fields kept; `gripper_contact_s` = `touch_s`. | H2, H3, M3, M4 |
| New top-level facts: `start_object_contacts` (with `end_object_contacts`), `start_support_pos_m` / `end_support_pos_m` (positions of non-root support bodies), `gripper_bodies`, tolerances, `last_frame_s`. | H2, H3 |
| Articulations: `type` (hinge/slide), `body` (the body the joint moves), `root` (its free-object root or null), `min`, `max`, `range` (if limited, else null), `move_s` (intervals where the speed of the joint value exceeds `joint_speed_tol` = 0.01 rad/s or m/s; the measured noise floor at rest is about 4e-4). | M3, pilot |
| Physics facts: `min_contact_dist_mm` (deepest contact, any pair), `deepest_contact`, `penetrations` (every body pair with dist < −`penetration_tol_m`, default 3 mm, with frame and object names), `penetration_frames` (frames with such a pair that does not involve an object with `in_view_frac == 0`). | H5, M4 |
| `ID.json` (schema_version 2) also stores: `state_checks`, `settings`, per-frame `frames` (episode time, source index, interpolated flag), per-object `depth_m` and `in_view`, `articulation_values` (121 values per non-robot joint), `contacts` (touching body pairs with dist per frame), `min_contact_per_frame`, per-frame camera poses if the camera moves. | H5, M6, pilot |
| State validation (`validate_states`): layout `time_qpos_qvel` needs width exactly 1 + nq + nv; the time column, if not constant, must have steps equal to 1/control_hz within 2 %, else error unless `allow_irregular_time=True` (then the clip is interpolated on the recorded times); `model.nmocap > 0` needs `mocap_pos` (T, nmocap, 3) and `mocap_quat` (T, nmocap, 4), which are interpolated and restored each frame; NaN/inf, fewer than 2 states, non-positive rate, zero quaternions, and `end_s < 0` are errors. The result is stored as `state_checks`. | H4, L2 |
| Settled start (default `settle_start=True`): the episode starts at the first recorded state s where every in-view free object touches a non-robot body (dist ≤ 1 mm) and moves slower than 2 cm/s (forward difference of recorded positions). Earlier states are never shown; padding holds state s. If padding is needed and a robot joint moves faster than 0.1 rad/s at s, or no settled state exists, `ValueError` (skip the demo or pass an `end_s` that needs no padding). Recorded as `facts.settle_skip_s`, `episode.settle` in `ID.json`; `pad_start_s` counts the hold of state s. MimicGen Stack: state 0 has the cubes 1 cm above the table, s = 1; 3 of Stack d0 demos 0–29 (3, 8, 11) raise. | M8, coordinator |
| `fix_asset_paths` looks up an installed package (value `None`) only if the XML uses its marker; clear error if it is missing. | M5 |
| Look-at camera: error for eye == target or fovy outside (0, 180); +y as up for vertical views; works with `<worldbody/>`. Orthographic and sensor-size cameras are rejected for pixel metadata. Pixels are projected with each frame's camera pose; points behind the camera have no pixel. | M6 |
| `ID_first.png` is frame 0 **decoded from the MP4** (the same imageio/ffmpeg path DiffSynth uses), not the pre-encode image. The renderer checks that the MP4 decodes to 121 frames, keeps only the 8 sheet frames in memory, writes all outputs under temporary names, and renames them only after success (JSON last); writer and renderer are closed in `finally`. | L3 |
| `manifest_line_v2(...)` builds a schema-2 line (facts and `clip_start_s` read from `ID.json`, sha1 of video and `ID.json`), and raises `ValueError` if any check that needs no video decoding fails. `extra` fields may not replace schema fields. | H1, H7 |

### Manifest schema 2

`schema_version` (2), `id`, `video` (relative path), `source`, `task`, `episode_key` (one recorded episode, shared by
both cameras and all windows, e.g. `mimicgen/core/stack_d0/demo_17`), `split` (`train`/`val`/`test`), `camera`,
`clip_start_s`, `evidence_type` (`sim_state` with facts, or `no_state` with `facts: null` and `claims: []`), `facts`,
`scene_text`, `action_text`, `prompt` (= `scene_text + " " + action_text` exactly), `claims`, `prompt_made_by`,
`visual_review` (`null` or `{"result": "pass"|"fail", "reviewer", "note"}`), `sidecar_sha1`, `video_sha1`.

### Claims

Each claim is `{"type", "object", "target"}`. Object claims name a free object (root name in `facts.objects`) whose
center is in view in at least one frame.

| type | holds if |
| --- | --- |
| `moves` | `moved_cm >= 2` |
| `lift` | `rise_cm >= 2` |
| `grasp` | `grasp_s` not empty |
| `touch` | `touch_s` not empty |
| `release` | `grasp_s` not empty and no gripper body in `end_supports` |
| `place_on` | target in `end_supports` and object end z > target end z (body origins) |
| `on` | target in `start_supports` and object start z > target start z (relation at the start) |
| `insert`, `in` | target in `end_supports` |
| `still` | free object: `moved_cm < 1`; joint (named in target, or by its body in object): max − min < 0.01 |
| `open`, `close`, `press`, `turn` | the joint (named by joint name or by its body name) has \|change\| ≥ 0.01 rad or m; direction not checked → `needs_visual_review` |

## check_dataset.py

- Needs only the standard library and the ffmpeg bundled with imageio-ffmpeg (no MuJoCo, no ffprobe).
- Per entry: status `pass`, `needs_visual_review` or `fail`, with all reasons; a malformed entry never stops the run. (H1)
- Strict schema and type checks; placeholders (`TODO`, `TBD`, `FIXME`, `SCENE`, `ACTION`, `PROMPT` as words, empty
  text, `{field}` or `<...>` leftovers) fail; exact prompt composition. (H1)
- Complete fact schema for `sim_state`; every claim checked against the named object or joint. (H1, H2)
- Verb scan of `action_text` (all inflections of lift, raise, pick, grasp, grab, grip, hold, carry, place, put, stack,
  insert, fit, lower, release, let go, drop, open, close, shut, push, pull, press, turn, rotate, twist, move, slide,
  roll, fall, touch, pour, tilt, flip, tip, topple, knock, throw, toss, hang, wipe, fold, stir, scoop). A verb not
  covered by a claim type makes the entry `needs_visual_review`. `open`/`opened`/`closed` directly before a noun
  ("the open drawer") and `close to` are noted, not flagged. (H2)
- `no_state` entries pass only with `visual_review.result == "pass"`; a failed visual review is a failure.
- Files: realpath containment of the video in the root; `ID_first.png` and `ID.json` present; sha1 of video and
  `ID.json` equal the manifest; `ID.json` must be schema 2 and match id, camera, frames, fps, size, `clip_start_s`,
  and the facts (deep equality). (H1, L1)
- Format (exact): mp4 container with one stream, h264, yuv420p, 832 × 480, square pixels, packet timestamps spaced
  exactly 1/24 s as a rational number, 121 frames decoded with exit code 0 and no decoder error output. A 23.999 fps
  file now fails. (M1)
- Penetration: fail only if a contact not involving an object never in view is deeper than
  `--max_penetration_mm` (default 10 mm). The facts keep the 3 mm list and counts for reporting. (H5, M4)
- Duplicate ids, duplicate videos (same real path) and duplicate `(episode_key, camera, clip_start_s)` fail every
  entry involved; an `episode_key` in two splits fails every entry of that episode. (M2, H7)
- Export: `metadata_train.csv`, `metadata_val.csv`, `metadata_test.csv` (`video,prompt`, passing clips only).
  `--quota SOURCE=N` selects exactly N passing train clips per source: episodes in sorted `episode_key` order, all
  clips of an episode or none; if N cannot be reached, no CSV is written and the exit code is 1. (M2, H7)
- `check_report.json`: settings, manifests read, per-entry status, reasons, review reasons, notes and video
  properties, summary by source and by split, split conflicts, quota result.

## Migration notes for the pipelines

- `mimicgen_pipeline/mimicgen_clips.py` already uses the new default prefixes. Other sources (LIBERO, ALOHA) must
  pass their own `gripper_prefixes` / `robot_prefixes`, and `hide_groups` if their visible geoms are in group 0.
- `gripper_contact_s` keeps its v1 meaning but now uses the 1 mm touch tolerance, so it can be shorter than in v1.
- Replace `manifest_line(...)` by `manifest_line_v2(root, video_relpath, source, task, episode_key, split, camera,
  scene_text, action_text, claims, prompt_made_by, ...)`.
- The checker writes `metadata_{train,val,test}.csv` instead of `metadata.csv`.

## Tests (`tests/`, run with `MUJOCO_GL=egl nice -n 10 ~/sim_video/.venv/bin/python ...`)

- `tests/test_unit.py`: 27 tests on synthetic scenes and manifests (contact candidate 3 cm apart, prefix
  matching including the Coffee cup-handle body, supports of parts, facts, every claim type, placeholders, prompt
  composition, missing or empty facts, split leakage, duplicates, quotas, path containment, exact fps and frame
  count with generated videos, state validation, look-at edge cases, finger groups (robosuite and ALOHA), the
  settled start with a hovering ball and a moving robot joint, and a toy render with irregular time and mocap
  through `manifest_line_v2` and the checker).
- `tests/test_real_clips.py`: renders Stack d0 demo_1 (both cameras, 0.3 s padding), Coffee, Hammer Cleanup and
  Kitchen demo_0, writes a v2 manifest with claims (visual reviews in `tests/real_clip_reviews.json`), runs the
  checker, quotas, a split-leak copy and mutated lines, checks the settled padding of the hovering Stack demo and
  the error for Stack demo_3 (padding with a moving arm), and prints the penetration and grasp measurements.
