"""LoRA fine-tuning of Wan2.2-TI2V-5B on the simulated robot clips of the training split (settings: README.md).

One training step i (batch size 1):
  1. the training clip of step i (data.ClipOrder: every clip once per epoch), all 121 frames at 832 x 480, and its
     prompt;
  2. torch.manual_seed(hashed_seed(seed, i)): the time step and the noise that the loss draws depend only on
     (seed, i), so a resumed run gets the same draws as an uninterrupted one;
  3. the loss of DiffSynth's training code (flow_matching.py) and its gradient with respect to the LoRA matrices;
  4. if the loss or the gradient is not finite, the step is skipped (no change of the LoRA matrices, the optimizer
     state or the EMA; the run stops after 3 skipped steps). Otherwise the gradient is clipped to total norm
     --clip_norm, AdamW makes update u with learning rate --lr x min(1, u / --warmup), and the exponential moving
     average (EMA) of the LoRA matrices is updated with beta_u = (1 - 1/u)^(gamma + 1).

Before the first step two checks run: only the LoRA matrices are trainable (all float32), and the LoRA layers
switched on with B = 0 give exactly the model output of the LoRA layers switched off.

Outputs in --out:
  log.jsonl                     one line per step
  val.jsonl                     one line per evaluation of the fixed validation loss, with every item
  lora_it%04d.safetensors       LoRA matrices every --save_every steps, at every epoch end and at the last step
  lora_ema_it%04d.safetensors   their EMA at the same steps (fixed validation loss of the EMA: epoch ends, last step)
  ckpt.pt                       the state to resume from: every --ckpt_every steps and after every pair of LoRA files
  settings.json                 sha256 of every model file (first start), the arguments and the start step of every call
Every file is written under a temporary name and then renamed, so a file is either complete or absent.
Resume: the same command with the same --out continues from ckpt.pt (read with weights_only=True); --epochs may be
larger than before. It stops if a model file has another sha256 than at the first start. If ckpt.pt is already at the
last step, a missing LoRA file of that step is written again from ckpt.pt.

    python train_lora.py --out ~/sim_video/lora_runs/main                   # 2 epochs, the reported run
    python train_lora.py --out <scratch folder> --max_steps 10              # a short test
"""
import argparse, contextlib, json, math, os, time

import numpy as np
import torch
from safetensors.torch import save_file

import data
import flow_matching as F
import wan_common as W

MAX_SKIPPED = 3          # stop after this many steps with a non-finite loss or gradient
# settings stored in ckpt.pt; a resumed call must use the same values
KEY_SETTINGS = ("lr", "warmup", "betas", "eps", "weight_decay", "clip_norm", "ema_rate", "rank", "seed", "frames",
                "height", "width", "val_clips", "val_timestep_ids", "val_seed")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output folder; an existing one is resumed")
    p.add_argument("--data", default=data.DATA, help="folder with robot_sim_videos_train/ and robot_sim_videos_val/")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=0, help="stop after this step (0: after the last epoch); a later call resumes")
    p.add_argument("--lr", type=float, default=1e-4, help="learning rate after the warm-up")
    p.add_argument("--warmup", type=int, default=100, help="number of updates of the linear warm-up")
    p.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.999])
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--weight_decay", type=float, default=0.001)
    p.add_argument("--clip_norm", type=float, default=0.1, help="largest total gradient norm (0: no clipping)")
    p.add_argument("--ema_rate", type=float, default=0.1, help="relative width s of the power-function EMA")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--seed", type=int, default=0, help="seed of the clip order, the LoRA matrices A and the step draws")
    p.add_argument("--frames", type=int, default=121)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--save_every", type=int, default=250, help="LoRA files and validation loss every this many steps")
    p.add_argument("--ckpt_every", type=int, default=50)
    p.add_argument("--val_clips", type=int, default=8, help="validation clips, evenly spaced in the validation split")
    p.add_argument("--val_timestep_ids", type=int, nargs="+", default=[100, 350, 600, 850, 950],
                   help="indices into the 1000 training time steps")
    p.add_argument("--val_seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--min_gpu_free_mb", type=float, default=40000, help="wait until this much GPU memory is free")
    p.add_argument("--min_ram_avail_gb", type=float, default=40, help="wait until this much RAM is available")
    return p.parse_args(argv)


def say(*text):
    print(time.strftime("%H:%M:%S"), *text, flush=True)


# ------------------------------------------------------------------ learning rate and EMA

def lr_of_update(u, lr, warmup):
    """Learning rate of optimizer update u = 1, 2, ...: linear warm-up over `warmup` updates, then constant."""
    return lr * min(1.0, u / warmup)


def ema_gamma(s):
    """Exponent gamma of the power-function EMA with relative width s: the largest real root of
    x^3 + 7 x^2 + (16 - s^-2) x + (12 - s^-2)."""
    return float(np.roots([1, 7, 16 - s ** -2, 12 - s ** -2]).real.max())


def ema_beta(u, gamma):
    """EMA factor of update u = 1, 2, ...; beta_1 = 0, so the EMA starts at the weights after the first update."""
    return (1.0 - 1.0 / u) ** (gamma + 1)


@torch.no_grad()
def ema_update(ema, params, beta):
    """ema <- beta ema + (1 - beta) w for every LoRA matrix w."""
    torch._foreach_mul_(ema, beta)
    torch._foreach_add_(ema, [p.detach() for p in params], alpha=1.0 - beta)


@contextlib.contextmanager
def ema_weights(params, ema):
    """Inside the `with` block the LoRA matrices hold the EMA values; afterwards their own values again."""
    saved = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, e in zip(params, ema):
            p.copy_(e)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, s in zip(params, saved):
                p.copy_(s)


# ------------------------------------------------------------------ one training step

def peek_randint(high):
    """The value that the next torch.randint(0, high, (1,)) on the global CPU generator returns, without using it up."""
    state = torch.get_rng_state()
    value = int(torch.randint(0, high, (1,)))
    torch.set_rng_state(state)
    return value


def train_step(module, recorder, params, opt, ema, clip, step, updates, a, gamma):
    """Training step `step` after `updates` applied updates. Returns the fields of its line in log.jsonl; "skipped"
    holds the reason when the step was skipped (then "update" is None and nothing has changed)."""
    pipe = module.pipe
    torch.manual_seed(data.hashed_seed(a.seed, step))
    timestep_id = peek_randint(len(pipe.scheduler.timesteps))      # the index FlowMatchSFTLoss draws below
    loss = module(clip)                                             # DiffSynth: pipeline units + FlowMatchSFTLoss
    if float(pipe.scheduler.timesteps[timestep_id].to(pipe.torch_dtype).float()) != recorder.timestep:
        raise RuntimeError("the time step given to the model is not the one drawn for this step")
    loss.backward()
    grads = [p.grad for p in params]
    assert all(g is not None for g in grads), "a LoRA matrix received no gradient"
    line = {"timestep_id": timestep_id, "timestep": recorder.timestep, "input_sha": recorder.input_sha,
            "weight": float(pipe.scheduler.training_weight(recorder.timestep_tensor)), "loss": float(loss)}
    nonfinite = int(torch.stack([(~torch.isfinite(g)).sum() for g in grads]).sum())
    reason, norm = None, None
    if not math.isfinite(line["loss"]):
        reason = "non-finite loss"
    elif nonfinite:
        reason = f"{nonfinite} non-finite gradient entries"
    else:
        total = torch.nn.utils.get_total_norm(grads)               # the norm that clip_grad_norm_ computes
        norm = float(total)
        if not math.isfinite(norm):
            reason = "non-finite gradient norm"
    if reason is not None:
        opt.zero_grad(set_to_none=True)
        return {**line, "grad_norm": norm, "skipped": reason, "update": None, "lr": None, "clip_factor": None, "ema_beta": None}
    factor = 1.0
    if a.clip_norm > 0:                                             # with get_total_norm: clip_grad_norm_ in two calls
        torch.nn.utils.clip_grads_with_norm_(params, a.clip_norm, total)
        factor = min(1.0, a.clip_norm / (norm + 1e-6))
    u = updates + 1
    lr = lr_of_update(u, a.lr, a.warmup)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
    opt.zero_grad(set_to_none=True)
    beta = ema_beta(u, gamma)
    ema_update(ema, params, beta)
    return {**line, "grad_norm": norm, "skipped": None, "update": u, "lr": lr, "clip_factor": factor, "ema_beta": beta}


# ------------------------------------------------------------------ files

def replace_durably(tmp, path):
    """Write the finished temporary file to disk, then rename it: after a reset the file is the old or the new one."""
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    replace_durably(path + ".tmp", path)


def append_line(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def truncate_log(path, step):
    """Keep the lines of a .jsonl log with "step" <= step (later lines were written after the checkpoint). A broken
    last line (the program stopped while writing it) is dropped."""
    if not os.path.exists(path):
        return
    lines = [l for l in open(path).read().split("\n") if l.strip()]
    keep = []
    for i, l in enumerate(lines):
        try:
            rec = json.loads(l)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                continue
            raise
        if rec["step"] <= step:
            keep.append(l)
    with open(path + ".tmp", "w") as f:
        f.writelines(l + "\n" for l in keep)
    replace_durably(path + ".tmp", path)


def write_lora_file(path, names, tensors):
    """A LoRA file in the format of wan_common.save_lora (same keys, order and bytes); tensors = [A, B] of every layer
    in the order of names. Written under a temporary name, then renamed."""
    state = {}
    for i, n in enumerate(names):
        state[f"{n}.lora_A.default.weight"] = tensors[2 * i].detach().float().cpu().contiguous()
        state[f"{n}.lora_B.default.weight"] = tensors[2 * i + 1].detach().float().cpu().contiguous()
    save_file(state, path + ".tmp")
    replace_durably(path + ".tmp", path)


def lora_paths(out, step):
    """{checkpoint field: path} of the raw and the EMA LoRA file of a step."""
    return {"params": os.path.join(out, f"lora_it{step:04d}.safetensors"),
            "ema": os.path.join(out, f"lora_ema_it{step:04d}.safetensors")}


def save_checkpoint(path, step, updates, skipped, settings, names, params, ema, opt):
    """ckpt.pt holds only tensors and plain Python values, so it loads with torch.load(weights_only=True)."""
    ck = {"step": step, "updates": updates, "skipped": skipped, "settings": settings, "names": list(names),
          "params": [p.detach().cpu() for p in params], "ema": [e.cpu() for e in ema], "optimizer": opt.state_dict()}
    torch.save(ck, path + ".tmp")
    replace_durably(path + ".tmp", path)


def load_checkpoint(path):
    """ckpt.pt read with weights_only=True: a file that holds any other object type is refused."""
    return torch.load(path, map_location="cpu", weights_only=True)


def complete_final_files(out, ck):
    """For a checkpoint at the last step: re-create a missing raw or EMA LoRA file of that step from the checkpoint."""
    for field, path in lora_paths(out, ck["step"]).items():
        if not os.path.exists(path):
            write_lora_file(path, ck["names"], ck[field])
            say(f"{os.path.basename(path)} was missing; written again from ckpt.pt")


def model_file_hashes():
    """sha256 of the content of every model file that the pipeline loads."""
    t0 = time.time()
    hashes = {name: F.file_sha256(path) for name, path in F.model_files().items()}
    say(f"sha256 of {len(hashes)} model files computed in {time.time() - t0:.0f} s")
    return hashes


# ------------------------------------------------------------------ start checks and validation

def start_checks(pipe, layers, params, validation):
    """1. Only the LoRA matrices are trainable, all float32. 2. With B = 0 (new layers) the LoRA layers switched on
    give exactly the model output of the LoRA layers switched off (validation item 0 at its first time step)."""
    if {id(p) for p in pipe.parameters() if p.requires_grad} != {id(p) for p in params} or \
            any(p.dtype != torch.float32 for p in params):
        raise SystemExit("start check 1 failed: other parameters than the LoRA matrices are trainable, or not float32")
    say(f"start check 1 passed: only the {len(params)} LoRA matrices of {len(layers)} layers are trainable "
        f"({sum(p.numel() for p in params)} parameters, float32)")
    assert all(float(m.lora_B.detach().abs().max()) == 0 for m in layers.values())
    validation.prepare()
    item, tid = validation.items[0], validation.timestep_ids[0]
    noise = validation.noise(0, tid, item["input_latents"])
    with torch.no_grad():
        on = F.fixed_loss(pipe, item, tid, noise)["prediction"].float()
        W.set_lora(layers, False)
        off = F.fixed_loss(pipe, item, tid, noise)["prediction"].float()
        W.set_lora(layers, True)
    diff = float((on - off).abs().max())
    if diff != 0:
        raise SystemExit(f"start check 2 failed: LoRA on with B = 0 differs from LoRA off by {diff}")
    say("start check 2 passed: LoRA on with B = 0 gives exactly the output of LoRA off")


def validate(path, validation, params, ema, step, weights):
    """Fixed validation loss of the raw or the EMA weights; one line in val.jsonl."""
    with ema_weights(params, ema) if weights == "ema" else contextlib.nullcontext():
        items = validation.evaluate()
    s = F.summarize(items)
    append_line(path, {"step": step, "weights": weights, **s, "items": items})
    say(f"validation step {step} ({weights} weights): loss {s['loss']:.6f}, loss of predicting zero {s['zero']:.4f}")
    if not math.isfinite(s["loss"]):
        raise SystemExit(f"the validation loss at step {step} is not finite")


# ------------------------------------------------------------------ main

def main():
    a = parse_args()
    torch.set_num_threads(a.threads)
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    ckpt_path, log_path, val_path = (os.path.join(out, f) for f in ("ckpt.pt", "log.jsonl", "val.jsonl"))
    train_rows = data.read_split(os.path.join(a.data, "robot_sim_videos_train"))
    val_all = data.read_split(os.path.join(a.data, "robot_sim_videos_val"))
    val_rows = [val_all[i] for i in data.evenly_spaced(len(val_all), a.val_clips)]
    n = len(train_rows)
    last = a.epochs * n if a.max_steps <= 0 else min(a.max_steps, a.epochs * n)
    settings = {**{k: getattr(a, k) for k in KEY_SETTINGS}, "train_clips": n}

    set_path = os.path.join(out, "settings.json")
    ck, start, updates, skipped = None, 0, 0, 0
    if os.path.exists(ckpt_path):                  # read on the CPU before the model is loaded
        ck = load_checkpoint(ckpt_path)
        diff = {k: (ck["settings"].get(k), v) for k, v in settings.items() if ck["settings"].get(k) != v}
        if diff:
            raise SystemExit(f"ckpt.pt was written with other settings (saved, now): {diff}")
        start, updates, skipped = ck["step"], ck["updates"], ck["skipped"]
        if skipped >= MAX_SKIPPED:
            raise SystemExit(f"the run stopped after {skipped} skipped steps (see log.jsonl); it is not continued")
        if start >= last:
            complete_final_files(out, ck)
            say(f"ckpt.pt is at step {start}; its LoRA files exist; nothing to train up to step {last}")
            return
    elif os.path.exists(log_path):
        raise SystemExit(f"{out} has a log.jsonl but no ckpt.pt: use a new --out folder")
    record = json.load(open(set_path)) if os.path.exists(set_path) else {"calls": []}
    hashes = model_file_hashes()
    if ck is None:
        record["model_files_sha256"] = hashes
    else:
        first = record["model_files_sha256"]
        changed = [name for name in set(hashes) | set(first) if hashes.get(name) != first.get(name)]
        if changed:
            raise SystemExit(f"model files differ from the first start of this run: {sorted(changed)}")
    W.wait_for_resources(a.min_gpu_free_mb, a.min_ram_avail_gb)

    pipe, layers, module, recorder = F.load_model(a.rank, a.seed)
    params = [p for m in layers.values() for p in (m.lora_A, m.lora_B)]
    validation = F.ValidationSet(module, val_rows, a.val_timestep_ids, a.val_seed, a.frames, a.height, a.width)
    start_checks(pipe, layers, params, validation)
    gamma = ema_gamma(a.ema_rate)
    opt = torch.optim.AdamW(params, lr=lr_of_update(1, a.lr, a.warmup), betas=tuple(a.betas), eps=a.eps,
                            weight_decay=a.weight_decay, fused=True)
    ema = [p.detach().clone() for p in params]
    if ck is not None:
        assert ck["names"] == list(layers), "ckpt.pt has other LoRA layers"
        with torch.no_grad():
            for x, v in zip(params + ema, ck["params"] + ck["ema"]):
                x.copy_(v)
        opt.load_state_dict(ck["optimizer"])
        del ck
        for path in (log_path, val_path):
            truncate_log(path, start)
        say(f"resumed from ckpt.pt at step {start} ({updates} updates, {skipped} skipped steps)")
    record["calls"].append({"start_step": start, "last_step": last, "args": vars(a), "train_clips": n,
                            "lora_layers": len(layers), "lora_parameters": sum(p.numel() for p in params), "ema_gamma": gamma,
                            "val_clips": [r["id"] for r in val_rows],
                            "val_timesteps": {str(t): float(pipe.scheduler.timesteps[t]) for t in a.val_timestep_ids},
                            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "time": time.strftime("%F %T")})
    write_json(set_path, record)
    say(f"{n} training clips ({n} steps per epoch); steps {start + 1} to {last}; EMA gamma {gamma:.6f}")

    if start == 0:
        validate(val_path, validation, params, ema, 0, "raw")
    order = data.ClipOrder(n, a.seed)
    for step in range(start + 1, last + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        epoch, index = order(step)
        row = train_rows[index]
        clip = {"video": data.load_clip(row["path"], a.frames, a.height, a.width), "prompt": row["prompt"]}
        line = train_step(module, recorder, params, opt, ema, clip, step, updates, a, gamma)
        torch.cuda.synchronize()
        if line["update"] is None:
            skipped += 1
        else:
            updates = line["update"]
        append_line(log_path, {"step": step, "epoch": epoch, "video": row["id"], **line, "seconds": round(time.time() - t0, 2),
                               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        say(f"step {step} (epoch {epoch}) {row['id']}: t {line['timestep']:.1f}, loss {line['loss']:.5f}, gradient norm "
            f"{line['grad_norm']}, " + (f"SKIPPED: {line['skipped']}" if line["skipped"] else f"learning rate {line['lr']:.4g}"))
        if skipped >= MAX_SKIPPED:
            save_checkpoint(ckpt_path, step, updates, skipped, settings, layers, params, ema, opt)
            raise SystemExit(f"{skipped} steps were skipped because of non-finite values (see log.jsonl)")
        epoch_end, final = step % n == 0, step == last
        if step % a.save_every == 0 or epoch_end or final:      # LoRA files first, the checkpoint of the step last
            for field, path in lora_paths(out, step).items():
                write_lora_file(path, list(layers), params if field == "params" else ema)
            validate(val_path, validation, params, ema, step, "raw")
            if epoch_end or final:
                validate(val_path, validation, params, ema, step, "ema")
        if step % a.ckpt_every == 0 or step % a.save_every == 0 or epoch_end or final:
            save_checkpoint(ckpt_path, step, updates, skipped, settings, layers, params, ema, opt)
    say(f"finished at step {last}")


if __name__ == "__main__":
    main()
