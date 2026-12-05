"""The training loss of Wan2.2-TI2V-5B (DiffSynth-Studio's flow-matching loss) and the fixed validation loss.

Training loss. DiffSynth's own code computes it: WanTrainingModule.get_pipeline_inputs and forward of
examples/wanvideo/model_training/train.py, with the settings of DiffSynth's LoRA recipe for Wan2.2-TI2V-5B (task "sft",
extra input "input_image" = frame 0 of the clip, gradient checkpointing on). The pipeline units encode the prompt
(umT5 text encoder), the clip (VAE latents) and frame 0 (the first-frame latent). Then
diffsynth.diffusion.loss.FlowMatchSFTLoss draws one of the 1000 training time steps uniformly and the noise, puts the
clean first-frame latent into latent frame 0, and returns w(t) times the mean squared error of the predicted velocity
on latent frames 1, 2, ... (README.md, "Formulas").

Fixed validation loss. fixed_loss repeats the lines of FlowMatchSFTLoss with a given time-step index and given noise in
place of the random draws. ValidationSet is a fixed list of clips x time-step indices with fixed noise, so its value
depends only on the LoRA weights.

check_diffsynth stops the program if the installed DiffSynth files differ from the ones this code was written for.
"""
import hashlib, importlib.util, os

import numpy as np
import torch

import wan_common as W
from data import load_clip

# sha256 of the DiffSynth-Studio files whose code computes the loss (paths relative to the DiffSynth source folder)
DIFFSYNTH_FILES = {
    "examples/wanvideo/model_training/train.py": "1bdd713d4267c96c73a60834da91b593340649e9a063f94795044c190e4675f8",
    "diffsynth/diffusion/loss.py": "d9d3df89bdd6db5e89ba15e9545c4b7f595a9d30a3089b6fcfec26ca28b973b7",
    "diffsynth/diffusion/flow_match.py": "63d9a490f0e08cdc56f1930078e7f57fa83053a6cebedff2eea6975b3521960e",
    "diffsynth/diffusion/training_module.py": "57589f54ee286c90a619af4495d9da6ffbb5cb80379a3d6f62b690fe64298a91",
}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(t):
    """First 16 hexadecimal digits of the sha256 of the bytes of a tensor."""
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def check_diffsynth():
    """Return the DiffSynth source folder; stop if one of DIFFSYNTH_FILES has another sha256."""
    import diffsynth
    root = os.path.dirname(os.path.dirname(os.path.abspath(diffsynth.__file__)))
    for name, expected in DIFFSYNTH_FILES.items():
        path = os.path.join(root, name)
        got = file_sha256(path) if os.path.isfile(path) else "missing"
        if got != expected:
            raise SystemExit(f"DiffSynth file {path} is not the version this code was written for "
                             f"(sha256 {got}, expected {expected})")
    return root


def training_module(pipe, root):
    """DiffSynth's WanTrainingModule around the loaded pipeline. Its __init__ is not run (it would load the model again
    and add its own LoRA layers); the attributes that forward uses get the values of the Wan2.2-TI2V-5B LoRA recipe."""
    spec = importlib.util.spec_from_file_location("diffsynth_wan_train", os.path.join(root, "examples/wanvideo/model_training/train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.WanTrainingModule.__new__(mod.WanTrainingModule)
    torch.nn.Module.__init__(m)
    m.pipe = pipe
    m.use_gradient_checkpointing, m.use_gradient_checkpointing_offload = True, False
    m.extra_inputs, m.fp8_models, m.task = ["input_image"], None, "sft"
    m.task_to_loss = {"sft": lambda pipe, shared, posi, nega: mod.FlowMatchSFTLoss(pipe, **shared, **posi)}  # as __init__
    m.max_timestep_boundary, m.min_timestep_boundary = 1.0, 0.0
    return m


class ModelInputRecorder:
    """Wraps pipe.model_fn. Keeps the time step and the sha256 of the noisy latents of the last model call, and stops
    the program if the clean first-frame latent is not part of the input."""

    def __init__(self, pipe):
        self.model_fn, self.timestep, self.timestep_tensor, self.input_sha = pipe.model_fn, None, None, None
        pipe.model_fn = self

    def __call__(self, **kw):
        if kw.get("first_frame_latents") is None or not kw.get("fuse_vae_embedding_in_latents"):
            raise RuntimeError("the model input has no clean first-frame latent in latent frame 0")
        self.timestep_tensor = kw["timestep"].detach()
        self.timestep = float(self.timestep_tensor.float().reshape(-1)[0])
        self.input_sha = tensor_sha(kw["latents"])
        return self.model_fn(**kw)


def model_files():
    """{name: path} of the files that wan_common.load_pipe reads: text encoder, the three DiT parts, VAE and the
    tokenizer files."""
    names = ["models_t5_umt5-xxl-enc-bf16.pth", *[f"diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)],
             "Wan2.2_VAE.pth"]
    tokenizer = os.path.join("google", "umt5-xxl")
    names += sorted(os.path.join(tokenizer, f) for f in os.listdir(os.path.join(W.MODEL_DIR, tokenizer)))
    return {n: os.path.join(W.MODEL_DIR, n) for n in names}


def load_model(rank=32, seed=0):
    """Wan2.2-TI2V-5B in bfloat16 with all weights frozen, the 1000 training time steps, and LoRA layers (A drawn after
    torch.manual_seed(seed), B = 0). Returns (pipe, LoRA layers, training module, recorder)."""
    root = check_diffsynth()
    pipe = W.load_pipe("cuda", torch.bfloat16)
    pipe.scheduler.set_timesteps(1000, training=True)
    pipe.freeze_except([])
    torch.manual_seed(seed)                        # the LoRA matrices A are drawn from the CUDA generator
    layers = W.add_lora(pipe.dit, rank)
    return pipe, layers, training_module(pipe, root), ModelInputRecorder(pipe)


@torch.no_grad()
def encode(module, video, prompt):
    """What FlowMatchSFTLoss receives (the first lines of WanTrainingModule.forward), without the PIL frames, the
    unused initial noise and the prompt text: latents, first-frame latent, prompt embedding and the model flags."""
    pipe = module.pipe
    inputs = module.get_pipeline_inputs({"video": video, "prompt": prompt})
    inputs = module.transfer_data_to_device(inputs, pipe.device, pipe.torch_dtype)
    for unit in pipe.units:
        inputs = pipe.unit_runner(unit, pipe, *inputs)
    full = {**inputs[0], **inputs[1]}
    return {k: v for k, v in full.items() if k not in ("input_video", "input_image", "noise", "latents", "prompt")}


def fixed_loss(pipe, inputs, timestep_id, noise):
    """The lines of FlowMatchSFTLoss with the time-step index and the noise given. Also returns the loss of predicting
    zero (mean square of the target on the same frames, same weight) and the model output."""
    inputs = dict(inputs)
    timestep = pipe.scheduler.timesteps[torch.tensor([int(timestep_id)])].to(dtype=pipe.torch_dtype, device=pipe.device)
    noise = noise * inputs.get("noise_scale", 1.0)
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    prediction = pipe.model_fn(**models, **inputs, timestep=timestep)
    weight = pipe.scheduler.training_weight(timestep)
    loss = torch.nn.functional.mse_loss(prediction[:, :, 1:].float(), target[:, :, 1:].float()) * weight
    zero = target[:, :, 1:].float().pow(2).mean() * weight
    return {"loss": float(loss), "zero": float(zero), "weight": float(weight),
            "timestep": float(timestep.float().reshape(-1)[0]), "prediction": prediction}


def noise_seed(seed, clip_index, timestep_id):
    """Seed of the noise of validation item (clip number clip_index in the list, time-step index timestep_id)."""
    return seed * 1000003 + 1000 * clip_index + timestep_id


class ValidationSet:
    """Fixed validation items: the given clips x time-step indices, each with its own fixed noise."""

    def __init__(self, module, rows, timestep_ids, seed=0, frames=121, height=480, width=832):
        self.module, self.rows, self.timestep_ids, self.seed = module, rows, list(timestep_ids), seed
        self.size, self.items = (frames, height, width), None

    def noise(self, clip_index, timestep_id, like):
        g = torch.Generator().manual_seed(noise_seed(self.seed, clip_index, timestep_id))
        return torch.randn(like.shape, generator=g, dtype=torch.float32).to(dtype=like.dtype, device=like.device)

    def prepare(self):
        """Encode every clip once and keep the results on the GPU (the global random generators are restored)."""
        if self.items is None:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                self.items = [encode(self.module, load_clip(r["path"], *self.size), r["prompt"]) for r in self.rows]

    @torch.no_grad()
    def evaluate(self):
        """One dict per item: clip, time-step index and time step, loss weight, loss, loss of predicting zero, and the
        sha256 of the item's inputs and of its noise (equal in two evaluations of the same item)."""
        self.prepare()
        out = []
        for ci, (row, item) in enumerate(zip(self.rows, self.items)):
            inputs_sha = tensor_sha(torch.cat([item["input_latents"].flatten(), item["first_frame_latents"].flatten(),
                                               item["context"].flatten()]))
            for tid in self.timestep_ids:
                noise = self.noise(ci, tid, item["input_latents"])
                r = fixed_loss(self.module.pipe, item, tid, noise)
                out.append({"clip": row["id"], "timestep_id": tid, "timestep": r["timestep"], "weight": r["weight"],
                            "loss": r["loss"], "zero": r["zero"], "inputs_sha": inputs_sha, "noise_sha": tensor_sha(noise)})
        return out


def summarize(items):
    """Mean loss and mean loss of predicting zero over all items and per time-step index."""
    by_t = {}
    for t in dict.fromkeys(x["timestep_id"] for x in items):
        sel = [x for x in items if x["timestep_id"] == t]
        by_t[str(t)] = {"loss": float(np.mean([x["loss"] for x in sel])), "zero": float(np.mean([x["zero"] for x in sel]))}
    return {"loss": float(np.mean([x["loss"] for x in items])), "zero": float(np.mean([x["zero"] for x in items])),
            "by_timestep_id": by_t}
