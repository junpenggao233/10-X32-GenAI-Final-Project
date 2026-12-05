# Final grading of generated test videos

This folder grades a set of generated test videos with the five checks of the rubric (count, force, shape,
contact, task) and writes the final grades, `consensus.csv`. Two AI graders grade every video; the checks on which
they disagree are decided in a second round, then by looking at frame strips, and finally by a human reviewer.

For Table 1 of the final report this procedure graded the baseline videos again, the videos of the three Track A
conditions (`track_A/`) and the LoRA videos of Track B (`track_B/`).

| File or folder | Content |
|---|---|
| `grade_videos.py` | the procedure, one step per call: `prepare`, `round1`, `compare`, `round2`, `strips`, `consensus`, `videos` |
| `summarize.py` | table rows from the final grades and the optical-flow error: pass rate per check, number of videos that pass all five checks, mean $`e_\mathrm{flow}`$ |

The exact texts that the graders receive are in `../GRADER_INSTRUCTIONS.md`.

## Inputs

- A folder with the generated videos `<id>_wan.mp4` (121 frames, 832 x 480, 24 fps).
- A folder with the 50 simulated test videos `<id>.mp4` (the ground truth; same size and length).
- A prompts file `{id: {condition: prompt}}` and the name of the condition: the prompt the model received.
- The list of test ids, their group and their order: `../grading/videos.csv` (the midway list), unless
  `--test-list` gives another CSV with the columns `id` and `group`.
- The rubric `../grading/rubric_v2.md` (rubric version 2 of the midway grading).

All files of one grading go into one grading folder, given by `--grading-dir`. The condition name defaults to the
name of that folder. In `videos.csv` the video paths are relative to the grading folder.

## The procedure

1. **Frame sheet** (`prepare`). One image per video, `sheets/<id>.jpg`: the generated frames at
   $`t = 0, 0.5, \dots, 5`$ s (11 frames) and the final frame of the simulated video (red label), as in the midway
   grading. `videos.csv` lists id, group, prompt, sheet and both video paths.
2. **Round 1** (`round1`). Each grader grades every video on its own with the rubric: for each check 1 = pass,
   0 = fail, and a failure only when it is clearly visible. A grader sees the frame sheet and the prompt, and may
   decode more frames of the generated video with ffmpeg. Output: `grades_claude.csv`, `grades_sol.csv` with
   notes (time and what is seen).
3. **Comparison** (`compare`). `disagreements.csv`: every pair (video, check) on which the two graders differ,
   with both graders' notes. The agreement per check is printed.
4. **Round 2** (`round2`). For each disagreement, both graders look at the video again, read both graders' notes
   and the rubric, and decide that check again: `round2_claude.csv`, `round2_sol.csv` (decision and a one-sentence
   reason).
5. **Frame strips** (`strips`). For each check on which the graders still disagree after round 2:
   `adjudication_strips/NN_<check>_<id>.jpg`, the generated frame above the simulated frame at $`t = 0`$ (and
   $`t = 5`$ s for the task check) and at the times that both round-2 reasons name. A person or an assistant looks
   at the strip (and, if needed, at more frames) and writes the decision and the reason into `adjudication.csv`
   (`id,check,decision,reason`). This file is written by hand; the script does not decide.
6. **Consensus** (`consensus`). For each video and check: the round-1 grade if both graders agree; else the
   round-2 decision if both agree; else the decision in `adjudication.csv`. If `human_review.csv` exists, its
   decisions replace any of these. Output: `consensus.csv` (`id,count,force,shape,contact,task`); the step stops
   if a decision is still open.
7. **Side-by-side videos** (`videos`). For every video with a disagreement:
   `disagreement_videos/NN_<round2|adjudicated>_<id>.mp4`, the simulated video (left) and the generated video
   (right), with both graders' answers of round 1 and round 2 and the final decision written below the video;
   `index.csv` lists every disputed check.
8. **Human review**. A human reviewer watches the side-by-side videos and writes decisions into
   `human_review.csv` (`id,check,decision,reason`). Running `consensus` again makes these decisions final.

## Graders and how they are called

| Grader | Program and model | Call |
|---|---|---|
| Claude Opus 5.5 | `claude -p`, model `claude-opus-5-5` | JSON output forced by `--json-schema`; system prompt "You are a careful grader of the physical correctness of robot videos."; tools `Read` and `Bash`, and Bash allowed only for `ffmpeg`, `ffprobe`, `ls`, `mkdir`; project settings only, no MCP servers, no slash commands, no saved session |
| Sol 6.2 | `codex exec`, model `gpt-6.2-sol`, reasoning effort high | frame sheet attached with `-i`; JSON output forced by `--output-schema`; sandbox `workspace-write`; user configuration ignored; no saved session |

- Each call runs in a new temporary folder that holds only `sheet.jpg` and `generated.mp4`. The request text is
  the rubric (its first paragraph to the end of the five checks), the inputs with the prompt, and the answer
  format; round 2 adds the disputed check, both graders' round-1 answers and notes, and the steps to decide again.
- An answer that does not have the required form is asked for again, up to 3 calls. Answers are stored in
  `raw_round1_<grader>.jsonl` and `raw_round2_<grader>.jsonl`, so a stopped step can be run again and only the
  missing answers are requested.
- `--workers 3`: at most 3 calls of one grader at the same time.
- Before each call the script waits until at least `--min-available-memory-gb` (default 18) GB of memory are
  available and the memory pressure (`avg10` in `/proc/pressure/memory`) is below 5 %.
- The request text says that a part of the prompt that starts with "Physical laws:", "Physical rules:" or
  "Timing from the physics simulation" was appended. These are the texts of the Track A conditions; the same
  request text was sent for the baseline and the Track B videos, whose prompts have no appended part.

## Commands

    E=evaluation/final_grading
    G=<grading folder>/<condition>
    python3 $E/grade_videos.py prepare --grading-dir $G --generated <folder with <id>_wan.mp4> \
        --simulated <folder with <id>.mp4> --prompts <prompts.json>
    nice -n 10 python3 $E/grade_videos.py round1 --grading-dir $G --grader claude > $G/round1_claude.log 2>&1 &
    nice -n 10 python3 $E/grade_videos.py round1 --grading-dir $G --grader sol > $G/round1_sol.log 2>&1 &
    wait
    python3 $E/grade_videos.py compare --grading-dir $G
    nice -n 10 python3 $E/grade_videos.py round2 --grading-dir $G --grader claude > $G/round2_claude.log 2>&1 &
    nice -n 10 python3 $E/grade_videos.py round2 --grading-dir $G --grader sol > $G/round2_sol.log 2>&1 &
    wait
    python3 $E/grade_videos.py strips --grading-dir $G
    # write $G/adjudication.csv (id,check,decision,reason), one row per frame strip
    python3 $E/grade_videos.py consensus --grading-dir $G
    python3 $E/grade_videos.py videos --grading-dir $G
    # a human reviewer writes $G/human_review.csv after watching $G/disagreement_videos/
    python3 $E/grade_videos.py consensus --grading-dir $G

`round1` and `round2` call the graders and need the programs `claude` and `codex` with access to the two models.
The other steps need only Python (numpy, Pillow) and ffmpeg. `strips` uses the Noto Sans font in
`/usr/share/fonts/truetype/noto/`.

Table rows: one `--row KEY NAME GRADING FLOW` per row, where GRADING is a grading folder or a `consensus.csv` file
alone and FLOW is a `metrics.csv` of `../flow/flow_metrics.py` (or `-`). The full command for the Track A table is
in `track_A/README.md`. For the baseline alone:

    python3 evaluation/final_grading/summarize.py --out <folder> \
        --row baseline "Baseline" <grading folder of the baseline> <metrics.csv of the baseline>

## Caveats

- All grades before the human review come from AI graders; the human reviewer decides only the checks on which the
  two graders disagreed in round 1.
- The graders can read files and run `ffmpeg` on the computer where they are called. Grade only videos and prompts
  that you produced yourself.
- A newer model version behind the grader programs can give other grades for the same request.
- Each video set has one video per test id: one video more or less changes a pass rate by 2 points (50 videos).
