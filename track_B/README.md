# Track B: LoRA fine-tuning of Wan2.2-TI2V-5B on the simulated robot videos

This folder fine-tunes the video model Wan2.2-TI2V-5B on the training split of our dataset (3748 simulated clips).
All original weights of the model stay frozen. Only small low-rank matrices added to the attention and MLP layers
(LoRA) are trained. The model reported in the paper is the exponential moving average (EMA) of these matrices after
2 epochs (7496 training steps).

## Settings

| Setting | Value | Reason |
|---|---|---|
| Model | Wan2.2-TI2V-5B in DiffSynth-Studio, bfloat16, all weights frozen | the model of the baseline |
| LoRA layers | linear layers `q`, `k`, `v`, `o` of self- and cross-attention and `ffn.0`, `ffn.2` of all 30 blocks: 300 layers, 80,609,280 trained numbers | the layers of DiffSynth's LoRA recipe for this model |
| LoRA rank, scale | $`r = 32`$, $`\alpha = 32`$, so the scale $`\alpha / r = 1`$ | as in the report |
| LoRA matrices | float32; $`A`$ Kaiming-uniform, $`B = 0`$ | float32 keeps small updates; $`B = 0`$ makes the start equal to the frozen model |
| Training example | one clip with its prompt; all 121 frames at 832 x 480, as they are; frame 0 is the given first frame | the size and length that Wan generates, so no resizing |
| Batch size | 1 clip per step, no gradient accumulation | as DiffSynth's training code; one step needs 31.5 GB of GPU memory |
| Clip order | a new random permutation of the 3748 clips in every epoch | every clip once per epoch |
| Loss | DiffSynth's flow-matching loss `FlowMatchSFTLoss` (formulas below), called through DiffSynth's own training module | the loss of DiffSynth's recipe for this model |
| Time step | uniform over the 1000 training time steps (shift 5) | DiffSynth recipe |
| Optimizer | AdamW, $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, $`\epsilon = 10^{-8}`$, weight decay 0.001 | standard values; small weight decay |
| Learning rate | $`10^{-4}`$ after a linear warm-up over 100 updates, then constant | DiffSynth's value for this model; it also gave a lower fixed validation loss than $`2.158 \cdot 10^{-5}`$ after 250 steps (0.05944 against 0.06019) |
| Gradient clipping | total norm 0.1 | about 8 times the median gradient norm (0.0127), so only outliers are clipped: 5 of 7496 steps |
| Non-finite loss or gradient | the step is skipped; the run stops after 3 such steps | a non-finite value points to a fault; training on the rest would hide it (no step was skipped) |
| EMA | power-function EMA with relative width $`s = 0.1`$ ($`\gamma = 6.9372`$), over the LoRA matrices | at both epoch ends the EMA weights had a lower validation loss than the last weights |
| Precision | frozen model in bfloat16 (forward and backward pass), LoRA part in float32, gradient checkpointing on | as DiffSynth's recipe and as the sampler |
| Epochs | 2 (7496 steps) | each clip is seen at two noise levels; see "Results" for the rule for more epochs |
| Validation during training | fixed validation loss of 8 validation clips x 5 time steps (40 items), every 250 steps | cheap (46 s); shows the trend |
| Validation at epoch ends | the same loss on 32 clips x 5 time steps (160 items), `validate_lora.py` | decides about another epoch |
| Seed | 0 (clip order, matrices $`A`$, time step and noise of every step) | reproducible; a resumed run gets the same draws |
| Test videos | DiffSynth `WanVideoPipeline`, bfloat16, default negative prompt, seed 0, 50 steps, guidance scale 5, 121 frames at 832 x 480, tiled VAE, 24 frames per second, quality 7 | exactly the sampling of the baseline, so a video differs from its baseline video only through the LoRA weights |

## Formulas

**Clip and latents.** A training clip is a video $`V = (v_0, \dots, v_{120})`$ of 121 RGB frames of 480 x 832 pixels
with a prompt (a text). The VAE encoder of Wan maps $`V`$ to the latents $`x_0 \in \mathbb{R}^{48 \times 31 \times 30 \times 52}`$
(channels x latent frames x height x width; latent frame 0 holds video frame 0, every further latent frame 4 video
frames, one latent position 16 x 16 pixels). Frame $`v_0`$ alone gives the first-frame latent
$`z \in \mathbb{R}^{48 \times 1 \times 30 \times 52}`$. The umT5 text encoder maps the prompt to the embedding $`c`$.

**Time steps.** The scheduler of Wan has 1000 training time steps. For $`j \in \{0, \dots, 999\}`$:

```math
s_j = 1 - \frac{j}{1000}, \qquad \sigma_j = \frac{5\, s_j}{1 + 4\, s_j}, \qquad t_j = 1000\, \sigma_j .
```

$`\sigma_j \in (0, 1]`$ is the noise level and $`t_j`$ the time step that the model receives. Index $`j = 0`$ is pure noise.

**Training loss of one step** (DiffSynth's `FlowMatchSFTLoss`):

1. Draw $`j`$ uniformly from $`\{0, \dots, 999\}`$ and $`\varepsilon \sim \mathcal{N}(0, I)`$ with the shape of $`x_0`$.
2. Round $`t_j`$ to bfloat16: $`\tilde t = \mathrm{bf16}(t_j)`$ (spacing 4 between 512 and 1024). The noise level and the
   weight are those of the nearest grid time step, $`\tilde\jmath = \arg\min_i \lvert t_i - \tilde t \rvert`$ and
   $`\sigma = \sigma_{\tilde\jmath}`$.
3. Noisy latents: $`x_\sigma = (1 - \sigma)\, x_0 + \sigma\, \varepsilon`$; then latent frame 0 of $`x_\sigma`$ is replaced
   by the clean first-frame latent $`z`$. The model gives the tokens of latent frame 0 the time step 0.
4. Target velocity: $`u = \varepsilon - x_0`$.
5. Loss, with the velocity model $`v_\theta`$ (a function of the noisy latents, the time step and $`c`$, with values of the
   shape of $`x_0`$) and the mean taken over all entries of latent frames $`1, \dots, 30`$:

```math
\ell(\theta) = w_{\tilde\jmath} \cdot \mathrm{mean}_{\text{latent frames } 1..30} \big( v_\theta(x_\sigma, \tilde t, c) - u \big)^2 .
```

The weight $`w`$ is DiffSynth's training weight:

```math
y_i = \exp\!\Big(-2 \Big(\frac{t_i - 500}{1000}\Big)^2\Big), \qquad w_i = \frac{1000\,(y_i - \min_k y_k)}{\sum_k (y_k - \min_k y_k)} .
```

$`w_i`$ is largest near $`t_i = 500`$ and $`w_0 = 0`$ at $`t_0 = 1000`$. The indices $`j = 0, \dots, 9`$ all round to
$`\tilde t = 1000`$, so about 1 % of the steps have loss 0 and gradient 0 (66 of the 7496 steps of the run). They are
kept as drawn.

**LoRA layer.** A frozen linear layer $`y = W_0 x + b`$ with $`W_0 \in \mathbb{R}^{d_\text{out} \times d_\text{in}}`$
becomes

```math
y = W_0 x + b + B A x, \qquad A \in \mathbb{R}^{r \times d_\text{in}},\; B \in \mathbb{R}^{d_\text{out} \times r},\; r = 32 .
```

$`\theta`$ denotes all matrices $`A`$ and $`B`$ of the 300 layers. Switching the LoRA layers off gives the frozen model.

**Update.** Let $`g_u = \nabla_\theta \ell`$ be the gradient of update $`u = 1, 2, \dots`$ and $`\lVert g_u \rVert`$ its
total Euclidean norm over all LoRA matrices. Clipping multiplies the gradient by
$`\min\big(1,\ 0.1 / (\lVert g_u \rVert + 10^{-6})\big)`$. AdamW (PyTorch, `fused=True`) then updates $`\theta`$ with the
learning rate

```math
\eta_u = 10^{-4} \cdot \min\!\Big(1, \frac{u}{100}\Big).
```

**EMA.** $`\bar\theta_0 = \theta_0`$ (the weights before training) and, after update $`u`$,

```math
\bar\theta_u = \beta_u\, \bar\theta_{u-1} + (1 - \beta_u)\, \theta_u, \qquad \beta_u = \Big(1 - \frac{1}{u}\Big)^{\gamma + 1},
```

with $`\gamma`$ the largest real root of $`x^3 + 7x^2 + (16 - s^{-2})\,x + (12 - s^{-2})`$ for $`s = 0.1`$, so
$`\gamma = 6.9372`$. Since $`\beta_1 = 0`$, the EMA starts at $`\theta_1`$. $`\bar\theta_u`$ is (to within $`10^{-7}`$ per weight
at $`u = 7496`$) the average of $`\theta_1, \dots, \theta_u`$ with weights proportional to $`i^\gamma`$; the standard
deviation of these weights is $`s \cdot u`$. This is the power-function EMA of Karras et al. (2024).

**Fixed validation loss.** The clips are the rows $`\mathrm{round}(k \cdot 100 / K)`$, $`k = 0, \dots, K - 1`$, of the
validation split (100 clips); $`K = 8`$ during training and $`K = 32`$ at the epoch ends. The time-step indices are
$`J = \{100, 350, 600, 850, 950\}`$ (time steps 978.3, 902.8, 769.2, 468.8 and 208.3). The noise
$`\varepsilon_{k,j}`$ of item $`(k, j)`$ comes from a `torch.Generator` seeded with $`1000003 \cdot q + 1000\,k + j`$, with
the validation seed $`q = 0`$. The function

```math
L_\text{val}(\theta) = \frac{1}{K \lvert J \rvert} \sum_{k=0}^{K-1} \sum_{j \in J} \ell(\theta;\ \text{clip } k,\ j,\ \varepsilon_{k,j})
```

depends only on the LoRA weights $`\theta`$; $`\ell`$ is the training loss with $`j`$ and $`\varepsilon`$ given instead of
drawn. Its value at the frozen model is $`L_\text{val} = 0.065102`$ for $`K = 32`$.

**Rule for another epoch.** Let $`e_k`$ be the value of $`L_\text{val}`$ ($`K = 32`$) at the EMA weights at the end of epoch
$`k`$, and $`e_0`$ its value at the frozen model. For clip $`c`$, let $`d_c`$ be the mean over the 5 time steps of clip $`c`$ at
epoch $`k`$ minus the same mean at epoch $`k - 1`$. With $`\bar d`$ the mean of the 32 values $`d_c`$ and
$`\mathrm{SE} = \mathrm{sd}(d_c) / \sqrt{32}`$ its standard error, another epoch is run only if

```math
e_k \le 0.99\, e_{k-1} \quad \text{and} \quad \bar d < -2\, \mathrm{SE}.
```

The time steps of one clip share its latents, so the clip, not the item, is the unit of the paired comparison.

## Files

| File | Content |
|---|---|
| `train_lora.py` | the trainer: options, start checks, training loop, EMA, logs, LoRA files, checkpoint and resume |
| `flow_matching.py` | the training loss through DiffSynth's own code, the fixed validation loss (`fixed_loss`, `ValidationSet`), the check of the DiffSynth version, loading the model with LoRA layers |
| `data.py` | reading a split's `metadata.csv`, the video reader, the order of the training clips in each epoch |
| `validate_lora.py` | fixed validation loss of saved LoRA files and of the frozen model; comparison table and the rule for another epoch |
| `generate_videos.py` | test videos with a LoRA file or with the LoRA layers switched off, with the sampling of the baseline |
| `wan_common.py` | byte-identical copy of `../bonus_RL/wan_common.py`: loading the pipeline, the LoRA layer, saving and loading LoRA files, the memory guard, the negative prompt |
| `tests/test_cpu.py` | CPU tests of the pure functions |

## Steps

The scripts read DiffSynth-Studio (installed with `pip install -e`), the model folder (`$WAN_MODEL_DIR`, default
`~/sim_video/models/Wan-AI/Wan2.2-TI2V-5B`) and the dataset release (`--data`, default
`~/sim_video/data/train_v1/split_v2/release/staging`). Training needs one GPU with about 40 GB of free memory.

1. **Tests** (CPU, a few seconds):

       python tests/test_cpu.py

2. **Training** (about 6.5 hours per epoch, 5.9 s per step, 31.5 GB of GPU memory):

       nice -n 10 python train_lora.py --out ~/sim_video/lora_runs/main

   If the program stops (for example a reset of the machine), the same command resumes from `ckpt.pt`. A longer run
   resumes with a larger `--epochs`. Every start first computes the sha256 of the model files (about 34 GB; the time
   is printed).

3. **Validation at the epoch ends** (about 3 minutes per file, plus 2 minutes to load the model and encode the 32 clips):

       R=~/sim_video/lora_runs/main
       python validate_lora.py --out $R/epoch_eval --lora none $R/lora_ema_it3748.safetensors $R/lora_ema_it7496.safetensors

   The table shows $`e_k`$, $`\bar d`$, its standard error and the rule. `--compare <json files>` prints the same table
   from files written before, without the GPU.

4. **Test videos** (about 2 minutes per video, 1.7 hours for 50):

       python generate_videos.py --lora $R/lora_ema_it7496.safetensors --out ~/sim_video/lora_runs/test50_ema7496

5. **Optical-flow error** $`e_\text{flow}`$ with `../evaluation/flow/flow_metrics.py` against the same simulated videos
   as the baseline. The script expects a folder with `ids.txt`, `videos/gen/<id>.mp4` and `videos/sim/<id>.mp4`:

       F=~/sim_video/lora_runs/flow_ema7496; mkdir -p $F/videos/gen $F/videos/sim
       cp ~/sim_video/metrics_test50/ids.txt $F/
       for id in $(cat $F/ids.txt); do
         ln -s ~/sim_video/lora_runs/test50_ema7496/${id}_wan.mp4 $F/videos/gen/$id.mp4
         ln -s ~/sim_video/metrics_test50/videos/sim/$id.mp4 $F/videos/sim/$id.mp4
       done
       python ../evaluation/flow/flow_metrics.py --root $F          # writes $F/out/metrics.csv

   The baseline has a mean $`e_\text{flow}`$ of 0.914 on the same 50 videos.

6. **Grading of the five checks** (count, force, shape, contact, task): with the procedure of Table 1 in
   `../evaluation/final_grading/` (commands in its README).

## Output files of the trainer

| File | Content |
|---|---|
| `log.jsonl` | one line per step: clip, time step, loss, gradient norm, learning rate |
| `val.jsonl` | one line per evaluation of the fixed validation loss, with every item |
| `lora_it%04d.safetensors`, `lora_ema_it%04d.safetensors` | the LoRA matrices and their EMA, every 250 steps and at every epoch end |
| `ckpt.pt` | the state to resume from (LoRA matrices, EMA, optimizer state, step) |
| `settings.json` | the arguments of every call and the sha256 of the model files |

## Results

**Fixed validation loss** ($`K = 32`$ clips x 5 time steps):

| Weights | $`L_\text{val}`$ | Change to the row above | $`\bar d`$ ± SE |
|---|---|---|---|
| frozen model | 0.065102 | | |
| EMA after epoch 1 (3748 steps) | 0.050681 | -22.15 % | -0.014422 ± 0.000693 |
| EMA after epoch 2 (7496 steps), reported model | 0.047558 | -6.16 % | -0.003123 ± 0.000154 |

The reported model is the EMA weights after 2 epochs. At the end of epoch 2 the rule for another epoch was still
met ($`e_2 \le 0.99\, e_1`$ and $`\bar d < -2\,\mathrm{SE}`$).

**Test set** (50 test videos, EMA weights after 2 epochs, sampling of the baseline). $`e_\text{flow}`$ is the mean over
the 50 videos. The pass rates come from the grading procedure of Table 1 (`../evaluation/final_grading/`: two
graders, a second round on disagreements, a decision on the rest, a review by a person); the baseline row is
the baseline videos graded by the same procedure.

| Model | Count | Force | Shape | Contact | Task | All five | $`e_\text{flow}`$ |
|---|---|---|---|---|---|---|---|
| Baseline (frozen model) | 20 % | 20 % | 10 % | 34 % | 0 % | 0 of 50 | 0.914 |
| LoRA, EMA after 2 epochs | 80 % | 66 % | 68 % | 76 % | 42 % | 17 of 50 | 0.671 |
