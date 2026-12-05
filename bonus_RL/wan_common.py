"""Shared helpers for the bonus track: load Wan2.2-TI2V-5B (DiffSynth-Studio), LoRA layers, one model evaluation,
first-frame conditioning, decoding, and a guard that waits while memory is short."""
import math, os, subprocess, time
import torch
from safetensors.torch import load_file, save_file

MODEL_DIR = os.environ.get("WAN_MODEL_DIR", os.path.expanduser("~/sim_video/models/Wan-AI/Wan2.2-TI2V-5B"))
# Negative prompt of the baseline (project/wan22_trial/wan_batch.py).
NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
LORA_TARGETS = ("q", "k", "v", "o", "ffn.0", "ffn.2")     # as in DiffSynth's Wan2.2-TI2V-5B LoRA example
TILE = dict(tiled=True, tile_size=(30, 52), tile_stride=(15, 26))   # defaults of WanVideoPipeline.__call__


def wait_for_resources(min_gpu_free_mb=0, min_ram_avail_gb=0, max_pressure=5.0, poll=60, max_wait_min=30):
    """Wait while the GPU that torch sees has less free memory than needed (and, where asked, while RAM is short or
    memory pressure is high). Gives up after max_wait_min, so a batch job never idles for hours.
    RAM check: MemAvailable of the machine; inside a container that shows the host, so pass 0 there."""
    import torch
    t0 = time.time()
    while True:
        gpu_free = torch.cuda.mem_get_info()[0] / 2**20 if min_gpu_free_mb > 0 else math.inf
        mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        ram = mem["MemAvailable"] / 2**20
        psi = float(open("/proc/pressure/memory").readline().split("avg10=")[1].split()[0]) if min_ram_avail_gb > 0 else 0.0
        if gpu_free >= min_gpu_free_mb and ram >= min_ram_avail_gb and psi < max_pressure:
            return
        if time.time() - t0 > max_wait_min * 60:
            raise SystemExit(f"resources not available after {max_wait_min} min: GPU free {gpu_free:.0f} MB "
                             f"(need {min_gpu_free_mb}), RAM available {ram:.0f} GB (need {min_ram_avail_gb}), pressure {psi} %")
        print(time.strftime("%H:%M:%S"), f"waiting: GPU free {gpu_free:.0f} MB (need {min_gpu_free_mb}), RAM available "
              f"{ram:.0f} GB (need {min_ram_avail_gb}), memory pressure avg10 {psi} %", flush=True)
        time.sleep(poll)


def load_pipe(device="cuda", dtype=torch.bfloat16):
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    shards = [f"{MODEL_DIR}/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    return WanVideoPipeline.from_pretrained(
        torch_dtype=dtype, device=device,
        model_configs=[ModelConfig(path=f"{MODEL_DIR}/models_t5_umt5-xxl-enc-bf16.pth"), ModelConfig(path=shards),
                       ModelConfig(path=f"{MODEL_DIR}/Wan2.2_VAE.pth")],
        tokenizer_config=ModelConfig(path=f"{MODEL_DIR}/google/umt5-xxl"))


class LoRALinear(torch.nn.Module):
    """y = base(x) + B A x. A and B are float32 (the base layer keeps its own dtype); B starts at zero, so the
    layer equals the base layer before training. enabled = False gives the base layer (the reference model)."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.lora_A = torch.nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=dev))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            d = torch.nn.functional.linear(torch.nn.functional.linear(x.float(), self.lora_A), self.lora_B)
            y = y + d.to(y.dtype)
        return y


def add_lora(dit, rank, targets=LORA_TARGETS):
    """Freeze the DiT and wrap every Linear whose name ends with one of `targets`. Returns {module name: LoRALinear}."""
    for p in dit.parameters():
        p.requires_grad_(False)
    names = [n for n, m in dit.named_modules()
             if isinstance(m, torch.nn.Linear) and any(n == t or n.endswith("." + t) for t in targets)]
    layers = {}
    for n in names:
        parent_name, _, child = n.rpartition(".")
        parent = dit.get_submodule(parent_name) if parent_name else dit
        layers[n] = LoRALinear(getattr(parent, child), rank)
        setattr(parent, child, layers[n])
    return layers


def set_lora(layers, enabled):
    for m in layers.values():
        m.enabled = enabled


def lora_state(layers):
    """State dict in the key format of DiffSynth / peft LoRA files (delta W = B A)."""
    sd = {}
    for n, m in layers.items():
        sd[f"{n}.lora_A.default.weight"] = m.lora_A.detach().float().cpu().contiguous()
        sd[f"{n}.lora_B.default.weight"] = m.lora_B.detach().float().cpu().contiguous()
    return sd


def save_lora(layers, path):
    save_file(lora_state(layers), path)


def _lora_pairs(path):
    """{module name: (A, B)} from a LoRA file with keys <name>.lora_A[.default].weight / lora_B[.default].weight.
    Files with other keys (for example alpha values, which would change the scale) are refused."""
    sd = load_file(path)
    pairs = {}
    for k, v in sd.items():
        k2 = k.replace(".default.", ".")
        for prefix in ("pipe.dit.", "diffusion_model."):
            if k2.startswith(prefix):
                k2 = k2[len(prefix):]
        for tag, key in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
            if k2.endswith(tag):
                name = k2[:-len(tag)]
                assert key not in pairs.setdefault(name, {}), f"{path}: two tensors for {name} {key}"
                assert torch.isfinite(v).all(), f"{path}: non-finite values in {k}"
                pairs[name][key] = v
                break
        else:
            raise AssertionError(f"{path}: unexpected key {k} (only lora_A / lora_B weights with scale 1 are supported)")
    assert pairs and all(set(p) == {"A", "B"} and p["A"].shape[0] == p["B"].shape[1] for p in pairs.values()), \
        f"{path}: incomplete A/B pairs"
    return pairs


def load_lora(layers, path):
    """Load a file written by save_lora into the LoRA layers (for resuming and for evaluation)."""
    load_lora_state(layers, _lora_pairs(path))


def load_lora_state(layers, pairs):
    assert set(pairs) == set(layers), "LoRA weights and model have different layers"
    for n, m in layers.items():
        assert pairs[n]["A"].shape == m.lora_A.shape and pairs[n]["B"].shape == m.lora_B.shape, f"{n}: shape differs"
        m.lora_A.data.copy_(pairs[n]["A"]); m.lora_B.data.copy_(pairs[n]["B"])


def fuse_lora_file(dit, path):
    """Add a trained LoRA (e.g. the Track B checkpoint, rank 32 with alpha 32, i.e. scale 1) into the base weights,
    W += B A. Call before add_lora; the result is then the frozen reference model of the GRPO run."""
    pairs = _lora_pairs(path)
    for n, p in pairs.items():
        lin = dit.get_submodule(n)
        assert isinstance(lin, torch.nn.Linear) and (p["B"].shape[0], p["A"].shape[1]) == tuple(lin.weight.shape), n
        delta = p["B"].to(lin.weight.device, torch.float32) @ p["A"].to(lin.weight.device, torch.float32)
        lin.weight.data.add_(delta.to(lin.weight.dtype))
    return len(pairs)


@torch.no_grad()
def encode_prompt(pipe, prompt):
    from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder
    return WanVideoUnit_PromptEmbedder().encode_prompt(pipe, prompt)


@torch.no_grad()
def encode_first_frame(pipe, image, height, width, num_frames):
    """Latent of the first frame (as WanVideoUnit_ImageEmbedderFused) and the shape of the whole video latent."""
    from diffsynth.pipelines.wan_video import WanVideoUnit_ImageEmbedderFused
    f = pipe.vae.upsampling_factor
    shape = (1, pipe.vae.model.z_dim, (num_frames - 1) // 4 + 1, height // f, width // f)
    lat = torch.zeros(shape, dtype=pipe.torch_dtype, device=pipe.device)
    out = WanVideoUnit_ImageEmbedderFused().process(pipe, image, lat, height, width, **TILE)
    assert out, "this DiT does not take the first frame inside the latents (expected Wan2.2-TI2V-5B)"
    return out["first_frame_latents"].float(), shape


def velocity(pipe, x, timestep, ctx, ctx_neg, cfg, grad=False):
    """Velocity with classifier-free guidance, v = v_neg + cfg (v_pos - v_neg), as float32.
    x: float32 latents with the first-frame latent in frame 0; timestep = scheduler.timesteps[j]."""
    ts = timestep.reshape(1).to(dtype=pipe.torch_dtype, device=pipe.device)
    kw = dict(dit=pipe.dit, latents=x.to(pipe.torch_dtype), timestep=ts, fuse_vae_embedding_in_latents=True,
              use_gradient_checkpointing=grad)
    v = pipe.model_fn(**kw, context=ctx).float()
    if cfg != 1.0:
        v_neg = pipe.model_fn(**kw, context=ctx_neg).float()
        v = v_neg + cfg * (v - v_neg)
    return v


@torch.no_grad()
def decode(pipe, x):
    """List of PIL frames from float32 latents."""
    video = pipe.vae.decode(x.to(pipe.torch_dtype), device=pipe.device, **TILE)
    return pipe.vae_output_to_video(video)
