"""Validation check of a GRPO run. The same validation conditions are generated with the frozen model and with the
LoRA weights saved after several numbers of training groups, always with the evaluation sampler of the report
(deterministic, 50 steps, guidance 5, seed 0: the settings of the baseline videos and of Table 1). The sampler has no
randomness besides the seed, so two videos of one condition differ only through the LoRA weights. Every video is
graded by the graders (Sol 6.2 and Claude, sheets with the simulation frames), one request per video.

  python val_eval.py --conditions <conditions.csv> --run <run folder with lora_it<k>.safetensors> \
      --out <folder> --iters 0,10,20,30,40,50          (0 = the frozen model)
Without 0 in the list (test-set step: only the final LoRA) the videos are generated and graded
in the same way, and the table has no difference to the frozen model.
  while it runs:  python3 vlm_reward.py serve --run_dir <folder> [--remote <ssh host>]

Writes <out>/it<k>/<id>.mp4, <out>/results.json (per video: settings, fingerprints of its inputs, seconds, difference
to the frozen model's video, reward and grades; saved after every video and every answer), the requests in
<out>/reward_io, and prints a table at the end. A stopped call can be repeated: finished videos and requests are
kept, but only if the conditions, the LoRA files and the settings are the same as before.
"""
import argparse, csv, glob, hashlib, json, math, os, time
import numpy as np
import torch
from PIL import Image
from diffsynth.utils.data import save_video
import wan_common as W
from reward import ExternalReward
from sheets import read_frames

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--conditions", required=True)
ap.add_argument("--run", required=True, help="folder of the training run (holds lora_it<k>.safetensors)")
ap.add_argument("--out", required=True)
ap.add_argument("--iters", default="0,10,20,30,40,50", help="numbers of trained groups to compare; 0 = frozen model")
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--cfg", type=float, default=5.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--width", type=int, default=832)
ap.add_argument("--num_frames", type=int, default=121)
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--device", default="cuda")
ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="use only the first conditions (for tests)")
ap.add_argument("--max_videos", type=int, default=48, help="refuse to start if models x conditions is larger (budget)")
ap.add_argument("--reward", choices=["external", "none"], default="external")
ap.add_argument("--graders", type=int, default=2, help="number of graders that must have answered for a valid reward")
ap.add_argument("--final_wait_min", type=float, default=5, help="after the last video: wait at most this long for the graders")
ap.add_argument("--no_precheck", action="store_true", help="skip the tiny-size pass over all models before the real pass")
ap.add_argument("--frozen_check", default=None, help="csv with a few of the conditions (ids are used): before the main pass the frozen "
                "model generates them, and the videos are compared with the videos of the same name in --frozen_ref")
ap.add_argument("--frozen_ref", default=None, help="folder with the reference videos <id>.mp4 (the baseline's videos of the report)")
ap.add_argument("--frozen_max_first", type=float, default=5.0, help="stop if the first frame of a check video differs from its reference "
                "by more than this mean absolute value (pixel range 0-255): then the inputs or the pipeline differ")
ap.add_argument("--check_only", action="store_true", help="check the input files and settings, then stop (needs no GPU)")
ap.add_argument("--min_gpu_free_mb", type=float, default=20000)
a = ap.parse_args()

torch.set_num_threads(a.threads)
say = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
iters = sorted({int(k) for k in a.iters.split(",")})
assert 0 <= iters[0] and iters[-1] <= 99, "iters: numbers of trained groups from 0 (the frozen model) to 99"
has_frozen = iters[0] == 0                     # without the frozen model there is no paired comparison in this call
rows = list(csv.DictReader(open(a.conditions, newline="")))
rows = rows[:a.limit] if a.limit else rows
assert 0 < len(rows) <= 100 and len({r["id"] for r in rows}) == len(rows), "conditions: 1 to 100 rows with unique ids"
assert len(iters) * len(rows) <= a.max_videos, f"{len(iters)} models x {len(rows)} conditions is more than --max_videos {a.max_videos}"
base = os.path.dirname(os.path.abspath(a.conditions))
lora_file = lambda k: os.path.join(a.run, f"lora_it{k:04d}.safetensors")
# everything that is needed later is checked now, before the model is loaded
missing = [p for p in [lora_file(k) for k in iters if k > 0]
           + [os.path.join(base, r[c]) for r in rows for c in ("first_frame", "sim_frames")] if not os.path.isfile(p)]
assert not missing, f"missing files: {missing}"
check_rows = []
if a.frozen_check:
    assert a.frozen_ref, "--frozen_check needs --frozen_ref"
    check_ids = [r["id"] for r in csv.DictReader(open(a.frozen_check, newline=""))]
    check_rows = [r for r in rows if r["id"] in check_ids]
    assert check_ids and len(check_rows) == len(check_ids), "--frozen_check: every id must be one of the conditions"
    missing = [p for p in [os.path.join(a.frozen_ref, r["id"] + ".mp4") for r in check_rows] if not os.path.isfile(p)]
    assert not missing, f"missing reference videos: {missing}"
run_args = os.path.join(a.run, "args.json")              # written by train_grpo.py
if os.path.exists(run_args):
    ra = json.load(open(run_args))
    assert not ra.get("init_lora"), "the run fused a LoRA into the base weights (--init_lora); this script has no such option"
    assert ra.get("rank", a.rank) == a.rank, f"the run used rank {ra.get('rank')}, not {a.rank}"


def sha(*parts):
    """Short fingerprint of byte strings and files (a path is read in blocks)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, bytes):
            h.update(p)
        else:
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    h.update(block)
    return h.hexdigest()[:16]


cond_print = {r["id"]: sha(r["prompt"].encode(), os.path.join(base, r["first_frame"]), os.path.join(base, r["sim_frames"])) for r in rows}
lora_print = {k: sha(lora_file(k)) if k else None for k in iters}
say(f"fingerprints of the LoRA files: {lora_print}")

res_path = os.path.join(a.out, "results.json")
results = json.load(open(res_path)) if os.path.exists(res_path) else {}
video = lambda k, r: os.path.join(a.out, f"it{k:04d}", r["id"] + ".mp4")
todo = [(k, r["id"]) for k in iters for r in rows if not (f"it{k:04d}/{r['id']}" in results and os.path.isfile(video(k, r)))]
say(f"models {iters}; {len(rows)} conditions; {a.steps} steps, guidance {a.cfg}, seed {a.seed}; {len(todo)} videos to generate")
if a.check_only:                              # before anything in the output folder is created or removed
    say("check only: conditions, LoRA files and settings are complete; nothing generated")
    raise SystemExit(0)
os.makedirs(a.out, exist_ok=True)
done_flag = os.path.join(a.out, "reward_io", "DONE")
if os.path.exists(done_flag):                 # left by an earlier call: the grader service would stop at once
    os.remove(done_flag)
pipe = layers = None
if todo:                                       # a repeated call that only collects rewards loads no model and needs no GPU
    W.wait_for_resources(a.min_gpu_free_mb if a.device.startswith("cuda") else 0)
    pipe = W.load_pipe(a.device, getattr(torch, a.dtype))
    layers = W.add_lora(pipe.dit, a.rank)      # switched off for the frozen model: the layer then returns base(x)
    say(f"LoRA: {len(layers)} layers")


def use_model(k):
    """Frozen model for k = 0, else the LoRA weights saved after k groups. Returns the rms of the LoRA matrices B."""
    W.set_lora(layers, k > 0)
    if k == 0:
        return 0.0
    W.load_lora(layers, lora_file(k))          # overwrites A and B of every layer (the file must hold all layers)
    rms = float(torch.sqrt(torch.stack([m.lora_B.detach().float().pow(2).mean() for m in layers.values()]).mean()))
    assert rms > 0, f"{lora_file(k)}: all B matrices are zero (an untrained LoRA)"
    return rms


def generate(r, path, **size):
    image = Image.open(os.path.join(base, r["first_frame"])).convert("RGB")
    video = pipe(prompt=r["prompt"], negative_prompt=W.NEGATIVE, input_image=image, seed=a.seed, cfg_scale=a.cfg,
                 **{**dict(height=a.height, width=a.width, num_frames=a.num_frames, num_inference_steps=a.steps), **size}, **W.TILE)
    save_video(video, path + ".tmp.mp4", fps=a.fps, quality=7)
    os.replace(path + ".tmp.mp4", path)        # a video file is complete or absent


def pixel_difference(p, q):
    """Mean absolute difference between two videos, in units of the 0-255 pixel range."""
    f, g = np.stack(read_frames(p)[0]).astype(np.float32), np.stack(read_frames(q)[0]).astype(np.float32)
    return float(np.abs(f - g).mean()) if f.shape == g.shape else float("nan")


if todo and not a.no_precheck:
    # Every model once at a tiny size (2 steps): finds a broken LoRA file or sampler call in a minute, not after an hour.
    d = os.path.join(a.out, "precheck")
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    for k in iters:
        rms = use_model(k)
        p = os.path.join(d, f"it{k:04d}.mp4")
        generate(rows[0], p, height=64, width=96, num_frames=9, num_inference_steps=2)
        say(f"precheck it {k}: rms of B {rms:.2e}" + (f", mean pixel difference to the frozen model's video "
            f"{pixel_difference(p, os.path.join(d, 'it0000.mp4')):.3f}" if has_frozen else ""))
    say(f"precheck passed in {time.time() - t0:.0f} s")

if todo and check_rows:
    # Does this machine give the reference videos? The frozen model (LoRA layers switched off: the stock pipeline)
    # generates a few conditions with the settings of the main pass. Later frames may differ between machines
    # (rounding differences grow over 50 steps); the first frame is the encoded input image and must agree.
    d = os.path.join(a.out, "frozen_check")
    os.makedirs(d, exist_ok=True)
    W.set_lora(layers, False)
    check, cj = {}, os.path.join(d, "check.json")
    if os.path.exists(cj):                        # a repeated call keeps the finished check (saves GPU time)
        old = json.load(open(cj))
        if all(r["id"] in old and os.path.isfile(os.path.join(d, r["id"] + ".mp4")) for r in check_rows):
            check = old
            say(f"frozen check: kept from the earlier call ({cj})")
    for r in ([] if check else check_rows):
        p, q = os.path.join(d, r["id"] + ".mp4"), os.path.join(a.frozen_ref, r["id"] + ".mp4")
        t0 = time.time()
        generate(r, p)
        f, g = np.stack(read_frames(p)[0]).astype(np.float32), np.stack(read_frames(q)[0]).astype(np.float32)
        assert f.shape == g.shape, f"frozen check {r['id']}: video shape {f.shape}, reference {g.shape}"
        diff = np.abs(f - g)
        check[r["id"]] = {"frames": len(f), "mean": float(diff.mean()), "max": float(diff.max()), "first_frame": float(diff[0].mean()),
                          "last_frame": float(diff[-1].mean()), "seconds": round(time.time() - t0, 1)}
        say(f"frozen check {r['id'][:50]}: {time.time() - t0:.0f} s, mean abs pixel difference to the reference video "
            f"{check[r['id']]['mean']:.3f}, max {check[r['id']]['max']:.0f}, first frame {check[r['id']]['first_frame']:.3f}, "
            f"last frame {check[r['id']]['last_frame']:.3f} (of 255)")
        del f, g, diff
    with open(cj, "w") as fh:
        json.dump(check, fh, indent=1)
    worst = max(c["first_frame"] for c in check.values())
    if worst > a.frozen_max_first:
        raise SystemExit(f"frozen check FAILED: a first frame differs from the reference by {worst:.2f} > {a.frozen_max_first} "
                         f"(inputs or pipeline differ from the baseline's); nothing else generated")
    # Reading rule, fixed before the run: the first frame only tests the input image. The sampler (seed, steps,
    # guidance, negative prompt, library version) is tested by the mean over all frames: below 3 of 255 on every
    # check video = this machine reproduces the reference videos; about 10 = as far away as an unrelated sample.
    allf = max(c["mean"] for c in check.values())
    say(f"frozen check: inputs agree (largest first-frame difference {worst:.3f}, limit {a.frozen_max_first}); largest "
        f"all-frame difference {allf:.3f}: " + ("the reference videos ARE reproduced (below 3)" if allf < 3 else
        "the reference videos are NOT reproduced (3 or more): compare with the reference grades as with another sample"))

reward = ExternalReward(a.out, base, timeout_h=24) if a.reward == "external" else None


def save_results():
    with open(res_path + ".tmp", "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    os.replace(res_path + ".tmp", res_path)


def request_for(code, key, path, r, mark):
    """The grading request of one video: the earlier one (answered or still waiting) if it was made for exactly this
    video, else a new one. `mark` (inputs and settings of the video) is stored next to the request as video.json."""
    old = sorted(glob.glob(os.path.join(a.out, "reward_io", f"it{code:04d}_*", "request.json")))
    for q in old:
        d = os.path.dirname(q)
        same = os.path.exists(os.path.join(d, "video.json")) and json.load(open(os.path.join(d, "video.json"))) == mark
        if not same:
            raise SystemExit(f"{d} is a request for another video than {key} (changed conditions, LoRA file or settings): "
                             f"use a new --out folder")
    if old:
        old.sort(key=lambda q: not os.path.exists(os.path.join(os.path.dirname(q), "rewards.json")))    # answered ones first
        return {"dir": os.path.dirname(old[0]), "nonce": json.load(open(old[0]))["nonce"], "n": 1, "t0": time.time()}
    h = reward.submit([path], r, code)
    with open(os.path.join(h["dir"], "video.json"), "w") as f:
        json.dump(mark, f)
    return h


handles, bad = {}, {}


def absorb():
    """Take over every answer that has arrived since the last call. Returns the number of videos with a valid reward."""
    new = False
    for key, h in handles.items():
        if results[key].get("reward") is not None or key in bad or not os.path.exists(os.path.join(h["dir"], "rewards.json")):
            continue
        try:
            g = reward.collect(h)[0]                 # checks the nonce and the number of results
            ok = g.get("parsed") == a.graders and isinstance(g.get("reward"), (int, float)) and -5.0 <= g["reward"] <= 1.0
            assert ok, f"not a valid reward from {a.graders} graders: reward {g.get('reward')}, parsed {g.get('parsed')}"
            results[key].update(reward=float(g["reward"]), parsed=g["parsed"], mean_grades=g.get("mean_grades"),
                                graders=g.get("graders"), request=os.path.basename(h["dir"]))
            new = True
        except Exception as e:                       # one bad answer must not stop the others
            bad[key] = f"{type(e).__name__}: {e}"
            say(f"answer for {key} is not usable: {bad[key][:200]}")
    if new:
        save_results()
    return sum(results[key].get("reward") is not None for key in handles)


t_start, active, rms = time.time(), None, None
for k in iters:
    os.makedirs(os.path.join(a.out, f"it{k:04d}"), exist_ok=True)
    for j, r in enumerate(rows):
        key, path = f"it{k:04d}/{r['id']}", video(k, r)
        settings = {"steps": a.steps, "cfg": a.cfg, "seed": a.seed, "height": a.height, "width": a.width,
                    "num_frames": a.num_frames, "fps": a.fps, "dtype": a.dtype, "rank": a.rank,
                    "lora": os.path.basename(lora_file(k)) if k else None, "lora_print": lora_print[k], "condition_print": cond_print[r["id"]]}
        old = results.get(key)
        if old and os.path.isfile(path):
            assert all(old.get(s) == v for s, v in settings.items()), \
                f"{a.out} holds a video {key} made with other conditions, LoRA weights or settings: use a new --out folder"
        else:
            assert (k, r["id"]) in todo
            if active != k:                    # the weights of model k are loaded when its first video is due
                rms, active = use_model(k), k
            t0 = time.time()
            generate(r, path)
            frozen = video(0, r)
            results[key] = {"it": k, "id": r["id"], **settings, "lora_B_rms": rms, "seconds": round(time.time() - t0, 1),
                            "pixel_difference_to_frozen": round(pixel_difference(path, frozen), 3) if has_frozen else None}
            save_results()
        note = ""
        if reward:
            handles[key] = request_for(k * 100 + j, key, path, r, {"key": key, **settings})     # request number: model and condition
            note = f"; valid rewards so far {absorb()}/{len(handles)}"
        say(f"it {k} condition {j} {r['id'][:60]}: {results[key]['seconds']:.0f} s, pixel difference to frozen "
            f"{results[key]['pixel_difference_to_frozen']}{note}")
say(f"all {len(iters) * len(rows)} videos are there after {(time.time() - t_start) / 60:.1f} min")

T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131]   # two-sided 95 %, 1..15 degrees of freedom
if reward:
    end, shown = time.time() + a.final_wait_min * 60, 0.0
    while absorb() + len(bad) < len(handles) and time.time() < end:
        if time.time() - shown > 30:
            say(f"waiting for the graders: {absorb()} of {len(handles)} videos have a reward")
            shown = time.time()
        time.sleep(5)
    got = absorb()
    lack = [key for key in handles if results[key].get("reward") is None]
    say(f"rewards for {got} of {len(handles)} videos" + (f" - PROVISIONAL table, no reward for: {lack}" if lack else ""))
    rw = lambda k, r: results.get(f"it{k:04d}/{r['id']}", {}).get("reward")
    print("  it   mean reward   mean difference to the frozen model (same conditions)   conditions higher / equal / lower", flush=True)
    for k in iters:
        d = np.array([rw(k, r) - rw(0, r) for r in rows if has_frozen and rw(k, r) is not None and rw(0, r) is not None])
        if len(d):
            se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
            print(f"  {k:2d}   {np.mean([rw(k, r) for r in rows if rw(k, r) is not None]):7.2f}       {d.mean():+.2f} +- {se:.2f} "
                  f"(standard error, n = {len(d)})          {int((d > 0).sum())} / {int((d == 0).sum())} / {int((d < 0).sum())}", flush=True)
        elif not has_frozen and any(rw(k, r) is not None for r in rows):
            v = [rw(k, r) for r in rows if rw(k, r) is not None]
            print(f"  {k:2d}   {np.mean(v):7.2f}       (n = {len(v)}; no frozen model in this call, so no paired difference)", flush=True)
    # per condition: mean reward of all LoRA models minus the reward of the frozen model (uses all videos; less grading noise)
    full = [r for r in rows if all(rw(k, r) is not None for k in iters)]
    if has_frozen and len(iters) > 1 and 1 < len(full) <= len(T95) + 1:
        d = np.array([np.mean([rw(k, r) for k in iters[1:]]) - rw(0, r) for r in full])
        half = T95[len(d) - 2] * d.std(ddof=1) / math.sqrt(len(d))
        print(f"  main summary, mean of the {len(iters) - 1} LoRA models minus frozen: mean {d.mean():+.2f}, 95 % interval "
              f"[{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] (t distribution, n = {len(d)})", flush=True)
    # the comparison fixed in advance: the last model against the frozen model
    k = iters[-1]
    d = np.array([rw(k, r) - rw(0, r) for r in rows if rw(k, r) is not None and rw(0, r) is not None])
    if has_frozen and k > 0 and 1 < len(d) <= len(T95) + 1:
        half = T95[len(d) - 2] * d.std(ddof=1) / math.sqrt(len(d))
        print(f"  main comparison, it {k} minus frozen: differences per condition {[round(float(x), 2) for x in d]}, mean {d.mean():+.2f}, "
              f"95 % interval [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] (t distribution, n = {len(d)})", flush=True)
    if not lack:
        open(done_flag, "w").close()               # the grader service stops when it sees this file
    else:
        raise SystemExit(f"{len(lack)} videos have no valid reward (is 'vlm_reward.py serve' running?); the videos and "
                         f"requests are kept, repeat the call to wait for them")
print("ALL DONE", flush=True)
