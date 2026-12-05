"""Bonus track of the midway report: GRPO fine-tuning of the LoRA weights of Wan2.2-TI2V-5B. The reward comes from
two graders, Sol 6.2 and Claude (see README.md for the formulas, reward.py and vlm_reward.py for the reward).

One iteration = one group:
  1. condition c = (first frame, prompt) drawn from the list --conditions;
  2. sample G videos with T denoising steps; every step is drawn from the Gaussian policy of sde.py, as the
     report states ("add Gaussian noise at every step"); --last_step ode makes the last step deterministic;
  3. decode the G videos and ask for a reward r_i for each (--reward external: the graders answer through files);
     while the graders work, the means of the frozen model for the KL term are computed, so the GPU does not wait;
  4. advantages A_i = (r_i - mean r) / std r over the videos that got a reward;
  5. for each such video and every denoising step (the advantage "weights all of its denoising steps"): recompute
     the policy mean with gradients, clipped GRPO loss + beta * KL to the frozen model. The G x T transitions are
     shuffled and split into batches of --accum; one AdamW step per batch (G = 8, T = 10, accum = 8: 10 steps).
Files in --out: log.jsonl (one line per group), videos/, reward_io/, ckpt.pt (LoRA + optimizer + iteration, written
after every group, previous one kept as ckpt_prev.pt), lora_it<k>.safetensors every --save_every groups.
A run that is started again with the same --out continues after the last finished group.
"""
import argparse, csv, hashlib, json, math, os, random, time
import numpy as np
import torch
from PIL import Image

import sde
import wan_common as W
import reward as R

# Settings that define the experiment: a run can only be continued with the same values.
KEY_ARGS = ["group", "steps", "height", "width", "num_frames", "cfg", "shift", "sde_std", "noise_level", "last_step",
            "train_steps_per_video", "accum", "lr", "clip_range", "beta", "adv_clip", "max_grad_norm", "rank",
            "init_lora", "reward", "seed", "dtype"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", required=True, help="CSV with id,prompt,first_frame,sim_frames (make_conditions.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=50, help="number of groups")
    p.add_argument("--group", type=int, default=8, help="G, videos per group")
    p.add_argument("--steps", type=int, default=10, help="T, denoising steps while training")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=121)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--shift", type=float, default=5.0)
    p.add_argument("--sde_std", choices=["wan_linear", "paper"], default="wan_linear")
    p.add_argument("--noise_level", type=float, default=None,
                   help="factor a on the diffusion coefficient (default: 1.0 for wan_linear, 0.7 for paper, as in Flow-GRPO)")
    p.add_argument("--last_step", choices=["ode", "sde"], default="sde")
    p.add_argument("--train_steps_per_video", type=int, default=0, help="stochastic steps trained per video (0 = all)")
    p.add_argument("--accum", type=int, default=8, help="transitions per optimizer step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip_range", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.01, help="weight of the KL term")
    p.add_argument("--adv_clip", type=float, default=5.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--init_lora", default=None, help="LoRA file fused into the base weights first (e.g. Track B)")
    p.add_argument("--reward", choices=["external", "motion"], default="external",
                   help="external: Sol 6.2 and Claude through 'vlm_reward.py serve'; motion: test reward, no grader")
    p.add_argument("--reward_timeout_h", type=float, default=12.0)
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--min_gpu_free_mb", type=float, default=30000)
    p.add_argument("--min_ram_avail_gb", type=float, default=0)
    p.add_argument("--selfcheck", action="store_true",
                   help="before training: compare the ODE mode of this sampler with the stock DiffSynth pipeline")
    a = p.parse_args()
    if a.noise_level is None:
        a.noise_level = 1.0 if a.sde_std == "wan_linear" else 0.7
    assert a.steps >= 2 and a.group >= 2 and a.accum >= 1 and a.noise_level > 0 and a.rank >= 1
    assert a.height % 32 == 0 and a.width % 32 == 0, "height and width must be multiples of 32"
    assert a.num_frames >= 5 and (a.num_frames - 1) % 4 == 0, "num_frames must be 4k + 1 and at least 5"
    return a


def new_noise(pipe, shape, seed):
    return pipe.generate_noise(shape, seed=seed, rand_device="cpu", torch_dtype=torch.float32)


@torch.no_grad()
def sample_video(pipe, a, cond, times, ts, g, stochastic, seed):
    """One trajectory: the states x_0 ... x_T (on the CPU) and the log-probability of every stochastic step."""
    gen = torch.Generator("cpu").manual_seed(seed + 1_000_003)
    x = new_noise(pipe, cond["shape"], seed)
    x[:, :, 0:1] = cond["z"]
    xs, logp = [x.cpu()], {}
    for j in range(len(times)):
        t, t_next = times[j], (times[j + 1] if j + 1 < len(times) else 0.0)
        v = W.velocity(pipe, x, ts[j], cond["ctx"], cond["ctx_neg"], a.cfg)
        if j in stochastic:
            mean, std = sde.sde_mean_std(x, v, t, t_next, g[j])
            eps = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device)
            x_next = mean + std * eps
            logp[j] = sde.logprob_mean(x_next[:, :, 1:], mean[:, :, 1:], std).item()
        else:
            x_next = sde.ode_step(x, v, t, t_next)
        x_next[:, :, 0:1] = cond["z"]
        x = x_next
        xs.append(x.cpu())
    return x, xs, logp


@torch.no_grad()
def reference_mean(pipe, a, layers, cond, times, ts, g, j, x):
    """Policy mean of the frozen model (LoRA off) for the stored state x_j, frames 1.., on the CPU."""
    x = x.to(pipe.device)
    t, t_next = times[j], (times[j + 1] if j + 1 < len(times) else 0.0)
    W.set_lora(layers, False)
    try:
        v_ref = W.velocity(pipe, x, ts[j], cond["ctx"], cond["ctx_neg"], a.cfg)
    finally:
        W.set_lora(layers, True)
    return sde.sde_mean_std(x, v_ref, t, t_next, g[j])[0][:, :, 1:].cpu()


def transition_loss(pipe, a, layers, cond, times, ts, g, j, x, x_next, logp_old, adv, mean_ref=None):
    """Loss of one stored transition (x_j -> x_{j+1}) with gradients to the LoRA weights.
    mean_ref: reference mean from reference_mean(), frames 1.. (needed when beta > 0)."""
    dev = pipe.device
    x, x_next = x.to(dev), x_next.to(dev)
    t, t_next = times[j], (times[j + 1] if j + 1 < len(times) else 0.0)
    v = W.velocity(pipe, x, ts[j], cond["ctx"], cond["ctx_neg"], a.cfg, grad=True)
    mean, std = sde.sde_mean_std(x, v, t, t_next, g[j])
    logp = sde.logprob_mean(x_next[:, :, 1:], mean[:, :, 1:], std)
    pg, ratio = sde.grpo_policy_loss(logp, torch.tensor([logp_old], device=dev), adv, a.clip_range)
    kl = torch.zeros(1, device=dev)
    if a.beta > 0:
        kl = sde.kl_mean(mean[:, :, 1:], mean_ref.to(dev), std)
    return (pg + a.beta * kl).mean(), pg.item(), kl.item(), ratio.item()


@torch.no_grad()
def selfcheck(pipe, a, cond, row, times, ts):
    """ODE mode of this sampler against WanVideoPipeline.__call__ with the same seed (decoded frames in [-1, 1]).
    In float32 the two agree exactly; in bfloat16 they differ a little, because the stock pipeline keeps the latents
    in bfloat16 between steps and this sampler keeps them in float32."""
    x = new_noise(pipe, cond["shape"], a.seed)
    x[:, :, 0:1] = cond["z"]
    for j in range(len(times)):
        t_next = times[j + 1] if j + 1 < len(times) else 0.0
        x = sde.ode_step(x, W.velocity(pipe, x, ts[j], cond["ctx"], cond["ctx_neg"], a.cfg), times[j], t_next)
        x[:, :, 0:1] = cond["z"]
    mine = pipe.vae.decode(x.to(pipe.torch_dtype), device=pipe.device, **W.TILE).float()
    stock = pipe(prompt=row["prompt"], negative_prompt=W.NEGATIVE, input_image=cond["image"], seed=a.seed,
                 height=a.height, width=a.width, num_frames=a.num_frames, num_inference_steps=a.steps,
                 cfg_scale=a.cfg, sigma_shift=a.shift, output_type="floatpoint", **W.TILE).float()
    pipe.scheduler.set_timesteps(a.steps, shift=a.shift)
    d = (mine - stock).abs()
    return {"max_abs_diff": d.max().item(), "mean_abs_diff": d.mean().item(), "stock_abs_mean": stock.abs().mean().item()}


def save_checkpoint(out, it_next, layers, opt, key):
    """One file with everything needed to continue, written under a temporary name and then renamed; the previous
    checkpoint is kept, so an interrupted save cannot leave the run without a complete checkpoint."""
    sd = W.lora_state(layers)
    assert all(torch.isfinite(v).all() for v in sd.values()), "non-finite LoRA weights: checkpoint not written"
    path, tmp, prev = os.path.join(out, "ckpt.pt"), os.path.join(out, "ckpt.tmp"), os.path.join(out, "ckpt_prev.pt")
    torch.save({"it": it_next, "lora": sd, "opt": opt.state_dict(), "key": key}, tmp)
    if os.path.exists(path):
        os.replace(path, prev)
    os.replace(tmp, path)


def lora_file(out, it_done):
    return os.path.join(out, f"lora_it{it_done:04d}.safetensors")


def export_lora(layers, out, it_done):
    """LoRA file of the state after it_done groups, written under a temporary name and then renamed, so that a file
    with this name is always complete."""
    assert all(torch.isfinite(v).all() for v in W.lora_state(layers).values()), "non-finite LoRA weights: file not written"
    path = lora_file(out, it_done)
    W.save_lora(layers, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def export_due(it_done, save_every, iters):
    """True if a LoRA file is written after it_done groups: every save_every groups and after the last group."""
    return it_done > 0 and (it_done % save_every == 0 or it_done == iters)


def load_checkpoint(out):
    for name in ("ckpt.pt", "ckpt_prev.pt"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            try:
                # weights_only: the file may hold only tensors and plain values; no other Python object is created
                return torch.load(p, map_location="cpu", weights_only=True), name
            except Exception as e:                      # a file cut short by a stop: fall back to the previous one
                print(f"cannot read {name}: {e}", flush=True)
    return None, None


def main():
    a = parse_args()
    torch.set_num_threads(a.threads)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    on_gpu = a.device.startswith("cuda")
    os.makedirs(os.path.join(a.out, "videos"), exist_ok=True)
    rows = list(csv.DictReader(open(a.conditions, newline="")))
    base = os.path.dirname(os.path.abspath(a.conditions))
    key = {k: getattr(a, k) for k in KEY_ARGS}
    key["conditions_sha256"] = hashlib.sha256(open(a.conditions, "rb").read()).hexdigest()

    ckpt, ckpt_name = load_checkpoint(a.out)
    if ckpt is not None:
        diff = {k: (ckpt["key"].get(k), v) for k, v in key.items() if ckpt["key"].get(k) != v}
        assert not diff, f"this run was started with other settings (saved, now): {diff}"
    else:
        json.dump({**vars(a), "conditions_sha256": key["conditions_sha256"]}, open(os.path.join(a.out, "args.json"), "w"), indent=1)
    W.wait_for_resources(a.min_gpu_free_mb if on_gpu else 0, a.min_ram_avail_gb)

    pipe = W.load_pipe(a.device, getattr(torch, a.dtype))
    if a.init_lora:
        print("fused LoRA layers from", a.init_lora, ":", W.fuse_lora_file(pipe.dit, a.init_lora), flush=True)
    layers = W.add_lora(pipe.dit, a.rank)
    assert len(layers) == 10 * len(pipe.dit.blocks), f"expected 10 LoRA layers per block, got {len(layers)}"
    params = [q for m in layers.values() for q in (m.lora_A, m.lora_B)]
    print(f"LoRA: {len(layers)} layers, rank {a.rank}, {sum(q.numel() for q in params) / 1e6:.1f} M trainable weights", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    start = 0
    if ckpt is not None:
        W.load_lora_state(layers, {n: {"A": ckpt["lora"][f"{n}.lora_A.default.weight"],
                                       "B": ckpt["lora"][f"{n}.lora_B.default.weight"]} for n in layers})
        opt.load_state_dict(ckpt["opt"]); start = ckpt["it"]
        del ckpt
        print(f"continuing after group {start} (from {ckpt_name})", flush=True)
        if export_due(start, a.save_every, a.iters) and not os.path.exists(lora_file(a.out, start)):
            # the checkpoint of group `start` exists but its LoRA file does not (the run was stopped between the two
            # writes): the checkpoint holds the same weights, so the file is written again from it
            print("LoRA file of this group was missing, written again:", export_lora(layers, a.out, start), flush=True)
        log_path = os.path.join(a.out, "log.jsonl")     # drop lines of groups that were not checkpointed
        if os.path.exists(log_path):
            keep = [l for l in open(log_path) if json.loads(l)["it"] < start]
            with open(log_path + ".tmp", "w") as f:
                f.writelines(keep)
            os.replace(log_path + ".tmp", log_path)

    # Text embeddings of every prompt once; then the text encoder leaves the GPU.
    ctx_neg = W.encode_prompt(pipe, W.NEGATIVE)
    ctx = {r["id"]: W.encode_prompt(pipe, r["prompt"]).cpu() for r in rows}

    pipe.scheduler.set_timesteps(a.steps, shift=a.shift)
    times = [float(s) for s in pipe.scheduler.sigmas]
    ts = pipe.scheduler.timesteps.clone()
    g = sde.diffusion_coeff(times, a.sde_std, a.noise_level)
    stochastic = set(range(a.steps if a.last_step == "sde" else a.steps - 1))
    step_std = {j: g[j] * (times[j] - (times[j + 1] if j + 1 < len(times) else 0.0)) ** 0.5 for j in sorted(stochastic)}
    assert all(math.isfinite(s) and s > 0 for s in step_std.values())
    print("flow times:", [round(t, 3) for t in times], "\ndiffusion coefficient g:", [round(x, 3) for x in g],
          "\nstd of the noise added per step:", [round(s, 3) for s in step_std.values()], flush=True)

    def condition(row):
        image = Image.open(os.path.join(base, row["first_frame"])).convert("RGB")
        z, shape = W.encode_first_frame(pipe, image, a.height, a.width, a.num_frames)
        return {"z": z, "shape": shape, "ctx": ctx[row["id"]].to(pipe.device), "ctx_neg": ctx_neg, "image": image}

    if a.selfcheck:
        res = selfcheck(pipe, a, condition(rows[0]), rows[0], times, ts)
        print("selfcheck, ODE mode vs stock pipeline:", res, flush=True)
        json.dump(res, open(os.path.join(a.out, "selfcheck.json"), "w"), indent=1)
        limit = 1e-4 if a.dtype == "float32" else 0.5 * res["stock_abs_mean"]     # bfloat16: rounding differs
        assert res["mean_abs_diff"] <= limit, "this sampler does not reproduce the stock pipeline"
    pipe.text_encoder = None                   # all prompts are encoded; frees about 11 GB
    if on_gpu:
        torch.cuda.empty_cache()

    reward_model = R.MotionReward() if a.reward == "motion" else R.ExternalReward(a.out, base, timeout_h=a.reward_timeout_h)
    from diffsynth.utils.data import save_video
    peak = lambda: ({"allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                     "reserved_gib": torch.cuda.max_memory_reserved() / 2**30} if on_gpu else None)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    for it in range(start, a.iters):
        t0 = time.time()
        rng = random.Random(f"{a.seed}-{it}")  # per iteration, so that a continued run draws the same conditions
        row = rows[rng.randrange(len(rows))]
        cond = condition(row)

        # 2. sample the group
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()
        W.set_lora(layers, True)
        trajs, paths = [], []
        for i in range(a.group):
            x, xs, logp = sample_video(pipe, a, cond, times, ts, g, stochastic, seed=a.seed * 1_000_000 + it * 1000 + i)
            path = os.path.join(a.out, "videos", f"it{it:04d}_{row['id']}_{i}.mp4")
            save_video(W.decode(pipe, x), path, fps=a.fps, quality=7)
            trajs.append((xs, logp)); paths.append(path)
        t_sample, mem_sample = time.time() - t0, peak()

        # 3. rewards (None = no valid grade for that video). The request goes out first; while the graders work,
        #    the reference means of the transitions that will be trained are computed.
        t1 = time.time()
        handle = reward_model.submit(paths, row, it)
        steps_of = {}
        for i in range(a.group):
            js = sorted(trajs[i][1])
            steps_of[i] = rng.sample(js, min(a.train_steps_per_video, len(js))) if a.train_steps_per_video else js
        ref = {}
        if a.beta > 0:
            for i in range(a.group):
                for j in steps_of[i]:
                    ref[(i, j)] = reference_mean(pipe, a, layers, cond, times, ts, g, j, trajs[i][0][j])
        t_ref = time.time() - t1
        graded = reward_model.collect(handle)
        rewards = [x["reward"] if x["reward"] is not None and math.isfinite(x["reward"]) else None for x in graded]
        t_reward = time.time() - t1

        # 4. advantages over the videos with a reward
        adv, has_signal = sde.group_advantages(rewards, clip=a.adv_clip)

        # 5. policy update
        t2 = time.time()
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()
        stats = {"pg": [], "kl": [], "ratio": [], "grad_norm": [], "ratio_before_update": []}
        skipped = 0
        if has_signal:
            pairs = [(i, j) for i in range(a.group) if adv[i] is not None for j in steps_of[i]]
            rng.shuffle(pairs)
            for b in range(0, len(pairs), a.accum):
                batch = pairs[b:b + a.accum]
                opt.zero_grad(set_to_none=True)
                for i, j in batch:
                    xs, logp = trajs[i]
                    loss, pg, kl, ratio = transition_loss(pipe, a, layers, cond, times, ts, g, j, xs[j], xs[j + 1], logp[j], adv[i],
                                                          ref.get((i, j)))
                    if not torch.isfinite(loss):
                        skipped += 1
                        continue
                    (loss / len(batch)).backward()
                    stats["pg"].append(pg); stats["kl"].append(kl); stats["ratio"].append(ratio)
                    if b == 0:
                        stats["ratio_before_update"].append(ratio)
                gn = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
                if torch.isfinite(gn):
                    opt.step(); stats["grad_norm"].append(gn.item())
                else:
                    skipped += len(batch)
            opt.zero_grad(set_to_none=True)
        t_train, mem_train = time.time() - t2, peak()

        mean = lambda v: float(np.mean(v)) if v else None
        valid = [r for r in rewards if r is not None]
        rec = {"it": it, "id": row["id"], "rewards": rewards, "reward_mean": mean(valid),
               "reward_std": float(np.std(valid)) if valid else None, "advantages": adv, "has_signal": has_signal,
               "videos_without_reward": len(rewards) - len(valid),
               "mean_grades": [x.get("mean_grades") for x in graded],
               "pg_loss": mean(stats["pg"]), "kl": mean(stats["kl"]),
               "ratio_minus_1_abs_mean": mean([abs(r - 1) for r in stats["ratio"]]),
               "ratio_before_update_max_dev": max([abs(r - 1) for r in stats["ratio_before_update"]], default=None),
               "clip_fraction": mean([abs(r - 1) > a.clip_range for r in stats["ratio"]]),
               "grad_norm": mean(stats["grad_norm"]), "optimizer_steps": len(stats["grad_norm"]),
               "transitions_trained": len(stats["ratio"]), "transitions_skipped_nonfinite": skipped,
               "seconds": {"sample_decode": t_sample, "reward_wait_total": t_reward, "reference_means": t_ref, "train": t_train},
               "peak_gpu": {"sample_decode": mem_sample, "train": mem_train}}
        if export_due(it + 1, a.save_every, a.iters):           # first the LoRA file, then the checkpoint that marks the
            export_lora(layers, a.out, it + 1)                  # group as done: a stop in between repeats the group
        save_checkpoint(a.out, it + 1, layers, opt, key)        # first the checkpoint, then the log line of the group
        log.write(json.dumps(rec) + "\n"); log.flush()
        with open(os.path.join(a.out, "reward_details.jsonl"), "a") as f:
            f.write(json.dumps({"it": it, "id": row["id"], "graded": graded}) + "\n")
        print(time.strftime("%H:%M:%S"), f"it {it} {row['id']} rewards {[None if r is None else round(r, 2) for r in rewards]} "
              f"signal {has_signal} pg {rec['pg_loss']} kl {rec['kl']} |ratio-1| {rec['ratio_minus_1_abs_mean']} "
              f"steps {rec['optimizer_steps']} times sample {t_sample:.0f} / reward+reference {t_reward:.0f} (reference {t_ref:.0f}) / "
              f"train {t_train:.0f} s", flush=True)
    if a.reward == "external":
        open(os.path.join(a.out, "reward_io", "DONE"), "w").close()     # tells 'vlm_reward.py serve' to stop
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
