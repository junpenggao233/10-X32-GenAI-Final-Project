# Simulation Guided Video Generation: project code

Code of the final project of the 10-X32 Generative AI course. A video model (Wan2.2-TI2V-5B) generates a 5-second robot manipulation video from
a first frame and a prompt; simulated videos of the same scenes are the ground truth. This repository holds the code that
makes the dataset of simulated videos, the code for training, validation and testing of the three experiments of
the report (one folder per track), and the code that evaluates generated test videos.

| Folder | Part of the report | Content |
|---|---|---|
| `data_generation/` | Dataset | rendering of the simulated clips from MimicGen, LIBERO and ALOHA episodes, prompts, the dataset checker, the train / validation / test split and the release archives |
| `baseline/` | Baseline | test videos of the unchanged model |
| `track_A/` | Track A | the unchanged model with a physics text appended to the prompt (three conditions): test videos |
| `track_B/` | Track B | supervised LoRA fine-tuning on the simulated training videos: training, validation loss, test videos |
| `bonus_RL/` | Bonus track: RL | GRPO fine-tuning of LoRA weights with a reward from two graders: training, validation check, test-set step |
| `evaluation/` | Metrics, Table 1 | `flow/`: optical-flow error against the simulated videos; `final_grading/`: grading of the five checks (count, force, shape, contact, task) by two graders with a human review; `grading/`: the earlier midway grading, whose test list and rubric the final grading uses |

Every folder has its own README with the steps in order and the commands.

## How to run

The steps below go from an empty machine to the numbers of the report. Each folder's README has the details of its
step. All paths are the defaults of the scripts; every script has options to use other folders.

### 1. Setup

- A Linux machine with one NVIDIA GPU: about 28 GB of GPU memory to generate videos, about 40 GB free to train the
  LoRA weights. `ffmpeg` on the path. Rendering the dataset needs MuJoCo with EGL (`MUJOCO_GL=egl`).
- Python 3.12 environment. `requirements.txt` lists every package of the environment we used; the main ones:

      python3.12 -m venv ~/sim_video/.venv && source ~/sim_video/.venv/bin/activate
      pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
      pip install transformers==5.23.0 accelerate==1.16.0 safetensors==0.8.0 peft==0.21.3 einops==0.8.2 ftfy==6.3.1 \
                  "imageio[ffmpeg]" pandas pillow numpy

- DiffSynth-Studio (the Wan pipeline), version 2.2.3, as a source folder:

      git clone https://github.com/modelscope/DiffSynth-Studio.git ~/sim_video/DiffSynth-Studio
      pip install -e ~/sim_video/DiffSynth-Studio

  `track_B/` runs DiffSynth's own training loss. Before it trains it compares the sha256 of the four DiffSynth files
  it calls with the values in `track_B/flow_matching.py` and stops with the name of a file that differs.
- The model Wan2.2-TI2V-5B (about 34 GB) in `~/sim_video/models/Wan-AI/Wan2.2-TI2V-5B`, or in the folder named by
  `WAN_MODEL_DIR`:

      huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir ~/sim_video/models/Wan-AI/Wan2.2-TI2V-5B

- Only for the optical-flow error: the RAFT source tree with `raft-things.pth` in `~/sim_video/third_party/RAFT-master`.
- Only for the grading and for the reward of the bonus track: the command-line programs `claude` and `codex`,
  logged in. `evaluation/GRADER_INSTRUCTIONS.md` shows the exact instructions the graders receive.
- Only for the dataset generation: the simulators and source trees listed in `data_generation/README.md`.

### 2. Where the files go

    ~/sim_video/
      .venv/                                   Python environment
      DiffSynth-Studio/                        source folder of the Wan pipeline
      models/Wan-AI/Wan2.2-TI2V-5B/            model weights
      third_party/RAFT-master/                 optical flow (evaluation)
      third_party/                             simulator source trees (dataset generation)
      data/{mimicgen,libero,aloha}/            downloaded episodes (dataset generation)
      data/train_v1/                           the generated dataset: <source>/<camera>/<id>.mp4, <id>_first.png, manifests
      data/train_v1/split_v2/release/staging/
        robot_sim_videos_train/                3748 videos + metadata.csv (video, prompt)   <- training reads this
        robot_sim_videos_val/                  100 videos + metadata.csv                    <- validation reads this
        robot_sim_videos_test/                 50 videos + metadata.csv                     <- test inputs come from this

The scripts write their own outputs (trained weights, generated videos, grades) into the folder given by `--out`.

### 3. Steps in order

1. **Generate the dataset** (`data_generation/README.md`: one numbered list per source). In short: render the clips of
   MimicGen, LIBERO and ALOHA into `~/sim_video/data/train_v1`, check them with `checker/v3_1/check_dataset.py`,
   make the split, and write the three split folders:

       cd data_generation/assemble
       python package_split_v2.py --report_list report_test50.csv      # writes .../split_v2/release/staging/robot_sim_videos_{train,val,test}

   `report_test50.csv` lists the 50 test videos of the report. Some steps of the dataset generation are done by
   hand (downloads, typing selected episode ids, viewing clips for the review); the README marks them.
   The finished dataset can also be downloaded: see "Data and trained weights" below.
2. **Test inputs.** One condition = the first frame of a simulated test video and its prompt:

       python bonus_RL/make_conditions.py --n 0 --out ~/sim_video/grpo/conditions/test50 \
           --split_dir ~/sim_video/data/train_v1/split_v2/release/staging/robot_sim_videos_test

3. **Baseline videos** (the unchanged model, about 2 minutes per video):

       cd track_B && python generate_videos.py --no_lora --out ~/sim_video/videos/baseline \
           --conditions ~/sim_video/grpo/conditions/test50/conditions.csv

   The videos of the report were made with `baseline/wan_batch.py` (same model and sampling) on the per-camera
   folders of the first test clips; `baseline/README.md` describes it.
4. **Track A** (physics text in the prompt, no training; `track_A/README.md`):

       python track_A/generate_videos.py --prompts track_A/prompts.json --out ~/sim_video/videos/track_a \
           --conditions laws_general,laws_rules,concrete_motion

   This script reads the first frames and simulated clips of the test videos from two fixed folders, named at the
   top of the script (`NEW_DIR` for the 30 ids of group `new`, `OLD_DIR` for the 20 ids `old_<camera>_<name>`).
5. **Track B** (LoRA fine-tuning; `track_B/README.md`): train, compare the saved weights on the validation split,
   generate the test videos.

       cd track_B
       python train_lora.py --out ~/sim_video/lora_runs/main                    # 2 epochs, about 6.5 hours per epoch
       R=~/sim_video/lora_runs/main
       python validate_lora.py --out $R/epoch_eval --lora none $R/lora_ema_it3748.safetensors $R/lora_ema_it7496.safetensors
       python generate_videos.py --lora $R/lora_ema_it7496.safetensors --out ~/sim_video/videos/track_b \
           --conditions ~/sim_video/grpo/conditions/test50/conditions.csv

6. **Bonus track** (GRPO; `bonus_RL/README.md`): the trainer and, for the whole run, the service that calls the graders.

       cd bonus_RL
       python make_conditions.py --n 64 --out ~/sim_video/grpo/conditions/train64 \
           --split_dir ~/sim_video/data/train_v1/split_v2/release/staging/robot_sim_videos_train
       python train_grpo.py --conditions ~/sim_video/grpo/conditions/train64/conditions.csv --out ~/sim_video/grpo/runs/main --iters 50
       python3 vlm_reward.py serve --run_dir ~/sim_video/grpo/runs/main          # in a second terminal
       python val_eval.py --conditions ~/sim_video/grpo/conditions/test50/conditions.csv --run ~/sim_video/grpo/runs/main \
           --out ~/sim_video/grpo/runs/main_test --iters 50

7. **Evaluate a set of generated test videos** (`evaluation/README.md`).
   Optical-flow error: a folder with `ids.txt`, `videos/gen/<id>.mp4` and `videos/sim/<id>.mp4`, then

       python evaluation/flow/flow_metrics.py --root <that folder>               # writes <that folder>/out/metrics.csv

   Grading of the five checks (`evaluation/final_grading/README.md` has every step): frame sheets, round 1 by both
   graders, comparison, round 2, frame strips, final grades, and the table.

       G=<grading folder>/<name>; E=evaluation/final_grading
       python3 $E/grade_videos.py prepare --grading-dir $G --generated <folder with <id>_wan.mp4> \
           --simulated <folder with <id>.mp4> --prompts track_A/prompts.json --condition baseline
       python3 $E/grade_videos.py round1 --grading-dir $G
       python3 $E/grade_videos.py compare --grading-dir $G
       python3 $E/grade_videos.py round2 --grading-dir $G
       python3 $E/grade_videos.py strips --grading-dir $G
       python3 $E/grade_videos.py consensus --grading-dir $G
       python3 $E/summarize.py --out <folder> --row <key> "<row name>" $G <metrics.csv of these videos>

   `--condition` names the prompt the videos were made with: `baseline` for the baseline, Track B and bonus-track
   videos, and `laws_general`, `laws_rules` or `concrete_motion` for the Track A videos.

## Results

Pass rate = percentage of the test videos that pass a check (higher is better); $`e_\mathrm{flow}`$ = mean
optical-flow error (lower is better). All rows use the final grading with its human review.

| Method | Videos | Count | Force | Shape | Contact | Task | All five | $`e_\mathrm{flow}`$ |
|---|---|---|---|---|---|---|---|---|
| Baseline | 50 | 20 % | 20 % | 10 % | 34 % | 0 % | 0 | 0.914 |
| A: general laws | 50 | 28 % | 24 % | 12 % | 40 % | 0 % | 0 | 0.912 |
| A: failure rules | 50 | 26 % | 26 % | 18 % | 30 % | 0 % | 0 | 0.910 |
| Baseline, the same 30 videos | 30 | 13 % | 20 % | 10 % | 23 % | 0 % | 0 | 0.909 |
| A: concrete motion | 30 | 20 % | 20 % | 10 % | 43 % | 3 % | 0 | 0.909 |
| B: LoRA fine-tuning | 50 | 80 % | 66 % | 68 % | 76 % | 42 % | 17 | 0.671 |

Bonus track: on the 50 test conditions the reward changed from $`-3.52`$ (frozen model) to $`-3.40`$ (GRPO), a paired
difference of $`+0.12`$ with a 95 % interval from $`-0.17`$ to $`+0.40`$, and $`e_\mathrm{flow}`$ from 0.914 to 0.911. The
reward has three levels per check and is not the grading of the table above.

## Data and trained weights

The dataset, the generated test videos and the trained weights are not part of this repository. They are in
[this Google Drive folder](https://drive.google.com/drive/folders/1gY-NXrNQ12JRs70nxgxnhUZkfZFznys-?usp=sharing):

| File | Content |
|---|---|
| `sim_guided_video_generation_data.zip` (2.7 GB) | `dataset/`: the 3748 training, 100 validation and 50 test clips; per clip the simulated video, the first frame and the data file, with the prompts in `metadata.csv`. `generated_videos/`: the test videos of the baseline, Track A, Track B and the bonus track. `code_data/`: the input images of the bonus-track runs, the sample clips of the dataset checker, and the result tables |
| `track_B_lora_ema_it7496.safetensors` (323 MB) | the LoRA weights of Track B (EMA after 2 epochs), for `track_B/generate_videos.py --lora` |
| `bonus_RL_lora_it0050.safetensors` (323 MB) | the LoRA weights of the bonus track (after 50 groups) |

To use the dataset with the default paths, unpack the three folders `dataset/robot_sim_videos_*` into
`~/sim_video/data/train_v1/split_v2/release/staging/`.

The Wan2.2-TI2V-5B model is not in that folder; "Setup" above says where to get it. Third-party code used:
DiffSynth-Studio (Wan pipeline), RAFT (optical flow), ACT (ALOHA simulation), and the MimicGen, robosuite-task-zoo
and LIBERO source trees for their assets.

## Tests

    python track_A/tests/test_video_records.py   # reuse rule of generated videos
    cd track_B && python tests/test_cpu.py        # video order, learning rate, EMA, validation items, files
    cd bonus_RL && python tests/test_math.py              # sampler, log-probability, loss, reward formula
    cd bonus_RL && python tests/test_reward_files.py      # file exchange between trainer and graders
    cd bonus_RL && python tests/test_checkpoint.py        # checkpoint and LoRA file of the trainer
    cd data_generation/checker/v3_1 && TMPDIR=<scratch folder> python tests/test_v3.py
    cd data_generation/simclip && MUJOCO_GL=egl python tests/test_unit.py
