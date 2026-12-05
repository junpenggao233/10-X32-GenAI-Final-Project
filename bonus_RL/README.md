# Bonus RL: GRPO fine-tuning of Wan2.2-TI2V-5B, reward from Sol 6.2 and Claude

Experiment setup for the paragraph "RL methods (Bonus Track)" of the report. The reward is graded by Sol 6.2 and
Claude (in the midway grading Sol 6.2 found 142 of 148 reference failures and Claude 119 of 148). The reward formula,
the grades and the training method are those of the report.

## What is trained

- Model: Wan2.2-TI2V-5B, frozen, plus LoRA layers (rank 32, $`\alpha = 32`$) on the attention projections and MLP layers
  (`q, k, v, o, ffn.0, ffn.2` of every block, 300 layers, 80.6 M weights). Only the LoRA weights $`\theta`$ are trained.
- Condition $`\mathbf{c}`$: the first frame of a simulated training video and its prompt.
- One iteration: one condition, a group of $`G`$ videos, the policy update on that group.

## Formulas (as in the report)

Flow time $`t \in [0,1]`$ is the noise level: $`\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\mathbf{x}_1`$ with data
$`\mathbf{x}_0`$ and noise $`\mathbf{x}_1 \sim \mathcal{N}(0, I)`$. The model predicts the velocity
$`\mathbf{v}_\theta(\mathbf{x}_t, t)`$. A step goes from $`t`$ to $`t' < t`$, $`\Delta t = t - t' > 0`$.

**1. Policy.** Each of the 10 denoising steps is drawn from
$`\pi_\theta(\mathbf{x}_{t'} \mid \mathbf{x}_t, \mathbf{c}) = \mathcal{N}(\boldsymbol{\mu}_\theta, \sigma_t^2 \Delta t\, I)`$ with

```math
\boldsymbol{\mu}_\theta = \mathbf{x}_t\Big(1 - \frac{\sigma_t^2}{2t}\Delta t\Big) - \mathbf{v}_\theta\Big(1 + \frac{\sigma_t^2 (1-t)}{2t}\Big)\Delta t .
```

With $`\sigma_t = 0`$ this is the usual deterministic step $`\mathbf{x}_t - \mathbf{v}_\theta \Delta t`$.

**2. Reward.** Each grader gives $`s_k \in \{0,1,2\}`$ (no, minor, severe violation) for count, force, shape, contact
and $`z \in \{0,1\}`$ for the task:

```math
r = z - \frac{1}{4}\big(2 s_1^2 + s_2^2 + s_3^2 + s_4^2\big) \in [-5, 1].
```

The reward of a video is the mean of $`r`$ over the two graders.

**3. Advantage.** $`A_i = (r_i - \mathrm{mean}(\mathbf{r})) / \mathrm{std}(\mathbf{r})`$ inside the group.

**4. Loss** for one stored step of video $`i`$, with $`\rho = \pi_\theta / \pi_{\theta_\text{old}}`$ and clip range $`\epsilon`$:

```math
L = -\min\big(\rho A_i,\ \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\, A_i\big) + \beta\, \frac{\lVert \boldsymbol{\mu}_\theta - \boldsymbol{\mu}_\text{ref} \rVert^2}{2 \sigma_t^2 \Delta t}.
```

$`\boldsymbol{\mu}_\text{ref}`$ is the mean of the frozen model (LoRA switched off). Every denoising step of every
graded video enters the loss.

## Reward: how the graders are used

- Input of a grader: one frame sheet per video and the prompt. The sheet shows, at $`t = 0, 0.5, \dots, 5`$ s, the
  generated frame and directly below it the frame of the simulation at the same time (`sheets.make_pair_sheet`).
  The simulation is the ground truth of the condition: the same first frame, a physically correct motion, the
  completed task. The graders are told to grade the generated video and to use the simulation as the reference;
  a motion that differs from the simulation but is physically correct is not a violation.
- Check texts: rubric version 2 of the midway grading. "Severe" (2) keeps the meaning of the old "fail"; "minor" (1)
  is a violation that is there but small, short or hard to see.
- Sol 6.2 is called through `codex exec` (model `gpt-6.2-sol`, reasoning effort high), Claude through `claude -p`
  (model `opus`). Both answers are forced to a fixed JSON form.
- The graders can run on another computer than the trainer. The trainer writes the sheets of a group and waits;
  `python3 vlm_reward.py serve` fetches them (on the same computer, or over ssh with `--remote`), grades them and
  writes the rewards back.
- A video for which no grader returns valid grades gets no reward and is left out of that group's update.

The exact text that the graders receive is in `../evaluation/GRADER_INSTRUCTIONS.md`, section 2.

## Choices that the report leaves open

| Choice | Value | Reason |
|---|---|---|
| $`\sigma_t`$ | $`t_1\, t`$, with $`t_1`$ the second time of the schedule (`--sde_std wan_linear`) | used by the Flow-GRPO code for Wan2.1; `--sde_std paper` gives $`a\sqrt{t/(1-t)}`$ |
| First latent frame | fixed to the encoded first frame, not part of $`\pi_\theta`$ | it is the condition |
| $`\log \pi`$ and KL | divided by the number of latent entries | as in the Flow-GRPO code; $`\epsilon`$ is set for this scaling |
| Guidance | scale 5 in sampling and in the loss | baseline setting; Flow-GRPO also trains with guidance |
| $`G`$, $`T`$ | 8, 10 | $`T`$ from the report; $`G`$ = 8 fits one GPU |
| Optimizer steps | the $`G \cdot T`$ = 80 transitions of a group are shuffled; one AdamW step per 8 transitions | several steps per group use the costly samples more than once; the clip range limits each |
| $`\epsilon`$, $`\beta`$, learning rate | $`10^{-3}`$, 0.01, $`10^{-4}`$ | $`\epsilon`$ and learning rate from the Flow-GRPO Wan2.1 setting; $`\beta`$ to be tuned |
| Advantage | $`\mathrm{std}`$ + $`10^{-4}`$ in the denominator, clipped to $`\pm 5`$, no update if all rewards are equal | as in the Flow-GRPO code |
| Arithmetic | latents in float32 between steps, model in bfloat16 | the stock pipeline (used for the test videos) keeps bfloat16 latents |

## Files

| File | Purpose |
|---|---|
| `sde.py` | policy mean and standard deviation, log-probability, KL, clipped loss, advantages |
| `reward.py` | reward formula; file exchange with the graders, with a check of every answer (the reward is computed again from the grades); a test reward without graders |
| `vlm_reward.py` | Sol 6.2 and Claude graders; `one`, `check`, `analyze`, `serve` commands |
| `sheets.py` | frame sheets of a video (with the simulation frames; midway layout) |
| `wan_common.py` | load Wan, LoRA layers, one model evaluation, first-frame latent, decoding, memory guard |
| `train_grpo.py` | the GRPO loop, checkpoints, continuing a stopped run |
| `make_conditions.py` | list of conditions (first frame, 11 simulation frames, prompt) from a split folder of the dataset release |
| `val_eval.py` | evaluation sampler (50 steps, guidance 5, seed 0) for the frozen model and for saved LoRA weights, one grading request per video, table of paired differences; used for the validation check and for the test set |
| `val_report.py`, `test_report.py` | the tables of the validation check and of the test-set step from the graders' answers |
| `compare_videos.py` | pixel difference between same-named videos of two folders |
| `grader_repeat_check.py` | grades cached frame sheets a second time: noise of one grading against the spread inside a group |
| (data) conditions | the inputs of the runs (first frame, 11 simulation frames and prompt per condition): `train64` (the 64 training conditions of the main run), `val8` (validation check), `test50_baseline_frames` (test set: the baseline's own input images), `pilot`. They are data and are kept outside the code folder (default place `~/sim_video/grpo/conditions/`); `make_conditions.py` writes them |
| `tests/test_math.py` | checks of `sde.py`, the reward formula and the advantages |
| `tests/test_reward_files.py` | checks of the file exchange between trainer and graders with stand-in graders (no grader is called): refused folder and file names, a cut-off result file, an answer whose reward does not follow from its grades |
| `tests/test_checkpoint.py` | checks of the checkpoint and of the LoRA file on a small stand-in for the model: reading with `weights_only=True`, writing under a temporary name, and writing a missing LoRA file again from the checkpoint |

## Steps

1. **Checks without a GPU** (under a minute): `python tests/test_math.py`, `python tests/test_reward_files.py`,
   `python tests/test_checkpoint.py`
2. **Conditions** (first frame, 11 simulation frames and prompt of each clip). They are data and are kept outside
   the code folder; they are made from the split folders of the dataset with:

       python make_conditions.py --split_dir <.../robot_sim_videos_train> --n 64 --out <conditions>/train64
       python make_conditions.py --split_dir <.../robot_sim_videos_val>   --n 8  --out <conditions>/val8
       python make_conditions.py --split_dir <.../robot_sim_videos_test>  --n 0  --out <conditions>/test50

3. **Reward check** (no GPU): both graders on generated and simulated test videos, compared with reference labels:
   `python3 vlm_reward.py check ...`, then `python3 vlm_reward.py analyze ...`.
4. **Training** (one GPU): the trainer and, for the whole run, the grader service.

       python train_grpo.py --conditions <conditions>/train64/conditions.csv --out <run folder> --iters 50
       python3 vlm_reward.py serve --run_dir <run folder> [--remote <ssh host of the trainer>]

   A group is $`G = 8`$ videos of one condition with $`T = 10`$ denoising steps; `--iters` is the number of groups. The
   same command continues a stopped run from its checkpoint. LoRA files `lora_it<k>.safetensors` are written every
   10 groups and after the last group.
5. **Validation check** (one GPU): 8 validation conditions x the frozen model and the saved LoRA files, with the
   evaluation sampler, graded by the same service; `val_report.py` prints the table.

       python val_eval.py --conditions <conditions>/val8/conditions.csv --run <run folder> --out <folder> --iters 0,10,20,30,40,50

6. **Test set** (one GPU): the final LoRA on the test conditions, then `test_report.py`.

       python val_eval.py --conditions <conditions>/test50/conditions.csv --run <run folder> --out <folder> --iters 50

## Results

- **Training** (50 groups of 8 videos, 800 gradings): the mean reward of a group did not rise; its mean over the
  run is $`-3.24`$.
- **Validation check** (8 conditions): LoRA after 50 groups minus frozen model, mean paired difference of the
  reward $`-0.06`$, 95 % interval from $`-0.94`$ to $`+0.82`$.
- **Test set** (50 conditions): reward $`-3.52`$ for the frozen model and $`-3.40`$ for the LoRA, paired difference
  $`+0.12`$, 95 % interval from $`-0.17`$ to $`+0.40`$. Sol 6.2 alone: $`+0.35`$ (from $`+0.03`$ to $`+0.67`$); Claude alone:
  $`-0.12`$ (from $`-0.47`$ to $`+0.24`$). Optical-flow error $`e_\mathrm{flow}`$: 0.914 and 0.911.

No measurable change of the reward: the interval of the difference contains 0 and the two graders disagree about
its sign.
