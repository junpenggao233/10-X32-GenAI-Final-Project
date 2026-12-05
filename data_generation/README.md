# Data generation: simulated robot videos with prompts

Makes the dataset of the report: 5-second videos of robot manipulation rendered from recorded simulation states,
each with a text prompt and a first frame. Three sources: MimicGen, LIBERO and ALOHA. The release has 3748 training,
100 validation and 50 test videos.

## What one clip is

A clip is written by `simclip/simclip.py` (`render_clip`) and consists of four files with the same id:

| File | Content |
|---|---|
| `<id>.mp4` | 832 x 480, 24 frames per second, 121 frames, H.264 (libx264, crf 18) |
| `<id>_first.png` | frame 0, decoded from the MP4 (the image the video model gets) |
| `<id>_sheet.png` | 8 frames of the clip on one sheet, for viewing |
| `<id>.json` | measured facts of the clip (sidecar file, schema 2): contacts, grasps, joint positions, speeds per frame |

One line per clip in a manifest file (`manifest_<source>.jsonl`, manifest schema 3) holds the prompt, the claims
that the prompt makes (for example `place_on`, `held_at_end`, `close`), and the hashes of the four files. The checker
evaluates every claim on the measured facts. `checker/v3_1/PIPELINE_GUIDE_v3.md` defines the schema, the claim types
and the wording rules.

## Folders

| Folder | Content |
|---|---|
| `simclip/` | the clip writer and the checker of render time (`check_dataset.py`, schema 2: a clip whose claims fail is rejected while rendering); `tests/` |
| `checker/v3_1/` | the checker of the release (manifest schema 3): checks of prompts, claims, files and review records, and the export of `metadata_<split>.csv`; `tests/` |
| `checker/v3_0/` | the checker version before the open/close tolerance was changed. The released LIBERO and ALOHA manifests were built with it, so their scripts still load it |
| (data) `sample_v2/` | 16 sample clips, input of the checker tests. They are data and are kept outside the code folder: default `~/sim_video/data/simclip_v3/sample_v2`, or the folder named by `SIMCLIP_SAMPLE` |
| `mimicgen/`, `libero/`, `aloha/` | one pipeline per source: download, selection of episodes, rendering, manifest, review records |
| `assemble/` | train / validation / test split and the release archives |

## Where the data is

All scripts read and write under `~/sim_video` (they use `os.path.expanduser`, so another `HOME` moves everything):

| Path | Content |
|---|---|
| `~/sim_video/data/train_v1` | the dataset: `<source>/<camera>/<id>.*`, `manifest_<source>.jsonl`, `reviews*.jsonl` |
| `~/sim_video/data/{mimicgen,libero,aloha}` | downloaded episode files and intermediate lists of each source |
| `~/sim_video/third_party` | source trees used for their assets: `mimicgen-main`, `robosuite-task-zoo-main`, `LIBERO-master`, `act-main` |
| `~/sim_video/.venv` | Python 3.12 with mujoco, robosuite (for its assets), h5py, numpy, Pillow, imageio with ffmpeg, huggingface_hub, pandas |
| `~/sim_video/third_party/aloha_env` | Python 3.10 with MuJoCo 2.3.3 and dm_control 1.0.9, only for `aloha/record_act_mj233.py` |

Rendering needs `MUJOCO_GL=egl`. No package version is pinned; every sidecar file records the MuJoCo version used.

## MimicGen (`mimicgen/`, 1810 clips)

1. `python download_core.py stack_d0 stack_d1 <task>_d0 ...`: episode files from Hugging Face (`amandlek/mimicgen_datasets`).
2. `python make_jobs.py --out_dir .`: `jobs_full.json` (1806 jobs) and `jobs_spares.json` (260). Both are in this folder.
3. `MUJOCO_GL=egl python mimicgen_clips.py --jobs jobs_pilot.json`: the 5 pilot clips (they are part of the dataset).
4. `MUJOCO_GL=egl nice -n 10 python mimicgen_clips.py --full --worker K --workers N`, once per worker: all clips, with
   prompts from `mimicgen_prompts.py`. An episode whose claims fail is replaced by a spare. `status.py` shows progress.
5. `python finalize.py`: merges the workers' parts into `manifest_mimicgen.jsonl` (schema 2).
6. By hand: copy that file to `manifest_v2.jsonl` (the next step overwrites `manifest_mimicgen.jsonl`).
7. `python reprompt_v3.py --src manifest_v2.jsonl`: schema-3 lines with the prompts of `mimicgen_prompts_v3.py`.
8. Review: `select_v3.py` (plan of round 1), `make_boards.py` (frame boards), viewing results written by hand to
   `review_v3/reviews_*.json`, `select_v3_round2.py` (later rounds), then `write_reviews_v3.py` writes
   `reviews_mimicgen.jsonl`. The plans and viewing results of all four rounds are in `review_v3/`.

`mimicgen_prompts.py` (schema 2) is still needed: it decides at render time which episodes are rejected.

## LIBERO (`libero/`, 2100 clips)

1. `python download_files.py <suite>/<task>_demo.hdf5 ...` (`candidates_download.txt` lists the 56 files).
2. `bash run_events.sh SHARD NSHARDS` (calls `events_stats.py`): events and facts of every episode.
3. `python start_speed.py`, then `python select_libero.py`: tasks, episodes and held-out tasks; writes `jobs_full.json`.
4. `python make_task_prompts.py`: prompt text and claims per task (`word_fixes.json`).
5. `MUJOCO_GL=egl nice -n 10 python render_libero.py JOBS.json [--shard 0 --nshards 2] [--log render_v2]`
   (cameras: `cameras_libero.json`; scene descriptions: `scene_texts.json`).
6. `python replace_failures.py`, then step 5 again on `jobs_replace.json`.
7. `python make_manifest.py --log render_v2,render_v2r --keep jobs_final.json`: schema-2 manifest.
8. `python make_manifest_v3.py`: schema-3 manifest (keeps the schema-2 file as `manifest_libero_v2.jsonl`).
   Do not run step 7 again after this step: it would overwrite the schema-3 manifest.
9. Review: `python review_v3.py --make <folder>`, `python make_verdicts.py`, `python review_v3.py --write <verdicts.json>`
   writes `reviews_libero.jsonl`. The plan of the review is in `review_v3/plan.json`.

Shared modules: `libero_common.py` (paths), `libero_cameras.py`, `libero_prompts.py`.

## ALOHA (`aloha/`, 294 clips)

1. `record_act_mj233.py --task {transfer_cube|insertion} --episodes 0-69` in the separate environment: scripted
   episodes with the unmodified ACT code (it prints one line per episode).
2. `python select_scripted.py --task <task> --use 63`: episodes to render (`lists/<task>_selection.json`).
3. `MUJOCO_GL=egl python render_aloha_scripted.py --task <task> --episodes <ids>`: two cameras per episode. The ids
   of step 2 are typed by hand.
4. By hand: download `lerobot/aloha_sim_transfer_cube_human` from Hugging Face.
5. `python human_list.py`: choice of the human episodes and their action texts (`lists/human_list.json`).
6. `python convert_aloha_human.py --episodes <ids>`: the recorded videos as clips (no simulation state).
7. `python make_manifest_aloha_v3.py`: schema-3 manifest and the review records.

`aloha_sim.py` is the shared module (model loading, tasks, episode files). Its own recorder (`run_episode`, `main`)
was replaced by step 1 and is not used.

## Check, split and release (`assemble/`)

1. Check: `python checker/v3_1/check_dataset.py --root ~/sim_video/data/train_v1 --manifests manifest_mimicgen.jsonl
   manifest_libero.jsonl manifest_aloha.jsonl --reviews reviews.jsonl reviews_libero.jsonl reviews_mimicgen.jsonl
   --check-only --out <folder>`. With `--allocation <json>` in place of `--check-only` it also exports
   `metadata_<split>.csv`.
2. `set_test_split.py`: marked the ALOHA human episodes 0 to 9 as test (first baseline inputs).
3. `make_split.py`: 50 test and 100 validation episodes, in proportion to the sources, one camera per episode.
4. `make_split_v2.py`: the split of the report. It keeps the 100 validation episodes, takes as test the 30 episodes
   of the first baseline batch plus the 10 MimicGen episodes graded earlier, and returns the rest to training.
5. `package_split_v2.py --report_list report_test50.csv`: one folder and one archive per split (3748 / 100 / 50), checked
   by sha256. `assemble/report_test50.csv` lists the 50 test videos of the report (id, prompt, file, sha256).

`review_tools/`: `pick_spotcheck.py` (random clips for a spot check), `collect_review_data.py` and
`report_summary.py` (data of the review page).

## Tests

    cd checker/v3_1 && TMPDIR=<scratch folder> python tests/test_v3.py          # 32 tests, needs only ffmpeg
    cd simclip && MUJOCO_GL=egl python tests/test_unit.py                       # 27 tests, needs mujoco

`simclip/tests/test_real_clips.py` renders real MimicGen episodes and needs the downloaded files.

## Known limits

- The exact set of MimicGen episodes depends on which episodes were rejected at render time; the workers' logs are
  not in this folder.
- Steps marked "by hand" have no script.
- The sidecar files of the ALOHA scripted clips store the absolute path of the episode file.
- ALOHA scripted clips are not reproducible bit for bit: two renders of the same episode can differ in a few pixels.
  The measured facts in the sidecar files are equal. MimicGen and LIBERO renders are reproducible.
