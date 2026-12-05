# Track A: physics text in the prompt (no training)

Track A tests whether a text about physics in the prompt makes the generated videos more physically correct.
The model is Wan2.2-TI2V-5B, frozen: its weights are not changed. For each of the 50 test videos it receives the
first frame of the simulated clip and the baseline prompt with one physics text appended.

Everything except the prompt is the baseline's sampling (`baseline/wan_batch.py`): 50 sampling steps, guidance
scale 5.0, seed 0, 121 frames at 832 x 480, 24 fps, bfloat16, tiled VAE, the same negative prompt. So a difference
between a Track A row and the baseline row of the same grading comes from the prompt alone.

| File or folder | Content |
|---|---|
| `generate_videos.py` | generates the videos of the conditions in `prompts.json` |
| `video_records.py` | the record of the inputs of each generated video and the rule for reusing an existing video |
| `tests/test_video_records.py` | CPU test of the reuse rule (no model needed): `python3 track_A/tests/test_video_records.py` |
| `prompts.json` | the prompts: `{id: {condition: prompt}}` for the 50 test ids |

## Conditions

The appended text follows the baseline prompt after one space. The baseline prompt of a test id is the `prompt`
of that id in `evaluation/grading/videos.csv`.

| Key in `prompts.json` | Row name in the table | Appended text | Test videos |
|---|---|---|---|
| `baseline` | Baseline | nothing (these are the baseline videos of `baseline/`) | 50 |
| `laws_general` | A: general laws | `Physical laws: gravity acts on every object, and every motion follows Newton's second law, so an object changes its motion only when a force acts on it.` | 50 |
| `laws_rules` | A: failure rules | `Physical rules: The number of objects and robot arms stays the same for the whole video; nothing appears or disappears. Rigid objects keep their shape and size. Objects in contact do not pass through each other and push on each other only while they touch. There are no ghost forces: an object moves only while a gripper holds or pushes it, and it rests on its support once released.` | 50 |
| `concrete_motion` | A: concrete motion | one text per video (example below) | 30 |

`laws_general` and `laws_rules` append the same text to every prompt. The rules of `laws_rules` are written against
the failures seen in the baseline videos, one sentence each for the checks count, shape, contact and force.

`concrete_motion` appends, for each video, event times (in seconds) and distances (in centimeters) read from the
simulator state of that clip. Example, the full appended text for `aloha_insertion_scripted_038_top`:

> Timing from the physics simulation (the video is 5.0 s long): A gripper first touches the red peg at 1.2 s.
> The red peg is held from 1.3 s to 5.0 s. It is still held when the video ends. The red peg is lifted about
> 13 cm, moves about 20 cm in total. A gripper first touches the blue socket at 1.0 s. The blue socket is held
> from 1.0 s to 5.0 s. It is still held when the video ends. The blue socket is lifted about 13 cm, moves about
> 15 cm in total. Nothing else in the scene moves.

These texts exist for the 30 test videos of the group `new` in `evaluation/grading/videos.csv` (25 LIBERO, 4 ALOHA,
1 MimicGen), whose simulator state was available. The 20 videos of the group `old` have no `concrete_motion`
prompt. The script that wrote these texts is not part of this code.

## Steps

All commands run from the top folder of this code. Data, model weights and the DiffSynth-Studio source tree are under
`~/sim_video`, as for the baseline.

1. **Generate the videos** (one GPU, about 28 GB of GPU memory). Output: `<out>/<condition>/<id>_wan.mp4`, next to it `<id>_wan.record.json`, and
   `<out>/<condition>/results.json`.

       export PYTHONPATH=~/sim_video/DiffSynth-Studio
       python track_A/generate_videos.py --prompts track_A/prompts.json \
           --out ~/sim_video/track_a/videos --conditions laws_general,laws_rules,concrete_motion

   A video that already exists is reused only if its record `<id>_wan.record.json` matches the current inputs
   (prompt, first frame, model folder, sampling settings). Otherwise the script stops, or generates the video
   again with `--overwrite`.

2. **Optical-flow error** $`e_\mathrm{flow}`$ with `evaluation/flow/flow_metrics.py` (GPU, RAFT). The
   optical flow $`F_t(x) \in \mathbb{R}^2`$ is the displacement of pixel $`x`$ between two frames. With the flow
   $`F^\mathrm{gen}_t`$ of the generated video and $`F^\mathrm{sim}_t`$ of the simulated video,
   $`e_\mathrm{flow} = \sum_{t,x} \lVert F^\mathrm{gen}_t(x) - F^\mathrm{sim}_t(x) \rVert \,/\, \sum_{t,x} \big(\lVert F^\mathrm{gen}_t(x) \rVert + \lVert F^\mathrm{sim}_t(x) \rVert\big) \in [0, 1]`$;
   0 means the same motion. The script needs a folder with `ids.txt`, `videos/gen/<id>.mp4` and
   `videos/sim/<id>.mp4`; `<sim>` below is a folder with the 50 simulated test videos named `<id>.mp4`.

       cond=laws_general
       root=~/sim_video/track_a/flow/$cond; mkdir -p $root/videos/gen $root/videos/sim
       python -c "import json; P = json.load(open('track_A/prompts.json')); print('\n'.join(i for i in P if '$cond' in P[i]))" > $root/ids.txt
       while read -r id; do
         ln -sf ~/sim_video/track_a/videos/$cond/${id}_wan.mp4 $root/videos/gen/$id.mp4
         ln -sf <sim>/$id.mp4 $root/videos/sim/$id.mp4
       done < $root/ids.txt
       python evaluation/flow/flow_metrics.py --root $root      # writes $root/out/metrics.csv

3. **Grading** with `evaluation/final_grading/` (a computer with the two grader programs; see its README for the
   procedure). For each condition, with the generated videos copied to `<videos>/<condition>/`:

       G=<grading folder>/laws_general        # the folder name is the condition
       python3 evaluation/final_grading/grade_videos.py prepare --grading-dir $G \
           --generated <videos>/laws_general --simulated <sim> --prompts track_A/prompts.json
       # then the steps round1, compare, round2, strips, adjudication.csv by hand, consensus, videos,
       # human_review.csv, consensus again (evaluation/final_grading/README.md)

   The baseline videos were graded in the same way (condition `baseline`).

4. **Table** (`table.md`, `table.csv`, `per_video.csv`) from the grading folders `<grading>/<condition>` and the
   flow files `<flow>/<condition>/out/metrics.csv`:

       python3 evaluation/final_grading/summarize.py --out <folder> \
           --row baseline "Baseline" <grading>/baseline <flow>/baseline/out/metrics.csv \
           --row laws_general "A: general laws" <grading>/laws_general <flow>/laws_general/out/metrics.csv \
           --row laws_rules "A: failure rules" <grading>/laws_rules <flow>/laws_rules/out/metrics.csv \
           --row concrete_motion "A: concrete motion" <grading>/concrete_motion <flow>/concrete_motion/out/metrics.csv

## Results

| Method | Videos | Count | Force | Shape | Contact | Task | All five pass | $`e_\mathrm{flow}`$ (mean) |
|---|---|---|---|---|---|---|---|---|
| Baseline, midway grading (report Table 1) | 50 | 44% | 62% | 12% | 76% | 10% | 0 | 0.914 |
| Baseline, same graders as Track A, with a human reviewer's decisions | 50 | 20% | 20% | 10% | 34% | 0% | 0 | 0.914 |
| A: general laws, with a human reviewer's decisions | 50 | 28% | 24% | 12% | 40% | 0% | 0 | 0.912 |
| A: failure rules, with a human reviewer's decisions | 50 | 26% | 26% | 18% | 30% | 0% | 0 | 0.910 |
| Baseline, same graders as Track A, the same 30 videos, with a human reviewer's decisions | 30 | 13% | 20% | 10% | 23% | 0% | 0 | 0.909 |
| A: concrete motion, with a human reviewer's decisions | 30 | 20% | 20% | 10% | 43% | 3% | 0 | 0.909 |

How to read the table:

- A pass rate is the percentage of the videos that pass the check (higher is better). "All five pass" is the
  number of videos that pass all five checks. $`e_\mathrm{flow}`$: lower is better.
- Compare a Track A row with "Baseline, same graders as Track A". The midway row comes from other graders and
  an earlier rubric.
- `concrete_motion` covers 30 videos, so it has its own baseline row on the same 30 videos.

The generated videos, the grading files and the flow files are not part of this repository.
