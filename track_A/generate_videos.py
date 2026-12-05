"""Videos of the physics-prompt conditions: the unchanged Wan2.2-TI2V-5B with the prompts of prompts.json.

Same pipeline and settings as the baseline (baseline/wan_batch.py): DiffSynth WanVideoPipeline, bfloat16,
the default Chinese negative prompt, seed 0, 50 steps, guidance (cfg) 5.0, 121 frames at 832x480, 24 fps,
tiled VAE, save_video quality 7. Only the text prompt changes.

First frames (the same files the baseline used):
    new test clips:      ~/sim_video/data/train_v1/split_v1/test50/base/<id>_first.png
    old test clips:      ~/sim_video/data/tasks10/<camera>/<name>_first.png  for id = old_<camera>_<name>

Output: OUT/<condition>/<id>_wan.mp4, next to it <id>_wan.record.json (the inputs that produced the video, see
video_records.py), and OUT/<condition>/results.json (settings and seconds per video).
Reuse: an existing video is skipped only if its record matches the current inputs (prompt, first frame, model
folder, sampling settings), so a stopped run can be started again. An existing video without a record or with
another record stops the script with an error that names the video, before the model is loaded; with --overwrite
such videos are generated again.

Usage (one GPU; about 28 GB of GPU memory):
    python generate_videos.py --prompts prompts.json --out ~/sim_video/track_a/videos \
        --conditions laws_general,laws_rules,concrete_motion
    python generate_videos.py ... --conditions baseline --ids aloha_insertion_scripted_038_top   # reproduction check
"""
import argparse
import json
import os
import sys
import time

import imageio
import torch
from PIL import Image

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video

from video_records import make_record, remove_record, reuse_decision, write_record

HOME = os.path.expanduser("~")
MODEL_DIR = os.environ.get("WAN_MODEL_DIR", f"{HOME}/sim_video/models/Wan-AI/Wan2.2-TI2V-5B")
NEW_DIR = f"{HOME}/sim_video/data/train_v1/split_v1/test50/base"
OLD_DIR = f"{HOME}/sim_video/data/tasks10"
# Identical to NEGATIVE in baseline/wan_batch.py.
NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def sources(vid):
    """First-frame PNG and simulated clip of one test id."""
    if vid.startswith("old_"):
        for cam in ("threequarter", "agentview"):
            if vid.startswith(f"old_{cam}_"):
                name = vid[len(f"old_{cam}_"):]
                return f"{OLD_DIR}/{cam}/{name}_first.png", f"{OLD_DIR}/{cam}/{name}.mp4"
        raise ValueError(vid)
    return f"{NEW_DIR}/{vid}_first.png", f"{NEW_DIR}/{vid}.mp4"


def input_record(a, prompt, first, sim):
    """Record of the inputs of one video. Frames and size are read as in the generation loop of main(); tiled=True
    and quality=7 are the values of the pipe and save_video calls there."""
    reader = imageio.get_reader(sim)
    frames = reader.count_frames()
    reader.close()
    width, height = Image.open(first).convert("RGB").size
    return make_record(prompt, first, MODEL_DIR, NEGATIVE, steps=a.steps, cfg=a.cfg, seed=a.seed, frames=frames,
                       width=width, height=height, fps=a.fps, tiled=True, quality=7)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", default="laws_general,laws_rules,concrete_motion")
    p.add_argument("--ids", default="", help="comma-separated subset of ids (default: all)")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--overwrite", action="store_true",
                   help="generate again the existing videos whose record is missing or differs (default: stop)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    prompts = json.load(open(a.prompts))
    ids = [i for i in a.ids.split(",") if i] or list(prompts)
    conditions = a.conditions.split(",")

    # Check every input before loading the model, and decide for each existing video whether it can be reused.
    todo, conflicts, reused = [], [], 0
    for cond in conditions:
        for vid in ids:
            if cond not in prompts[vid]:
                continue
            first, sim = sources(vid)
            assert os.path.isfile(first) and os.path.isfile(sim), (vid, first, sim)
            record = input_record(a, prompts[vid][cond], first, sim)
            decision, reason = reuse_decision(os.path.join(os.path.expanduser(a.out), cond, f"{vid}_wan.mp4"), record)
            if decision == "reuse":
                reused += 1
            elif decision == "conflict" and not a.overwrite:
                conflicts.append(f"  {cond}/{vid}_wan.mp4: {reason}")
            else:
                todo.append((cond, vid, first, sim, record))
    if conflicts:
        sys.exit(f"{len(conflicts)} existing videos do not match the current inputs (--overwrite generates them "
                 "again):\n" + "\n".join(conflicts))
    print(f"{len(todo)} videos to generate in {conditions}, {reused} existing videos reused", flush=True)

    shards = [f"{MODEL_DIR}/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=f"{MODEL_DIR}/models_t5_umt5-xxl-enc-bf16.pth"),
                       ModelConfig(path=shards),
                       ModelConfig(path=f"{MODEL_DIR}/Wan2.2_VAE.pth")],
        tokenizer_config=ModelConfig(path=f"{MODEL_DIR}/google/umt5-xxl"),
    )
    gpu = torch.cuda.get_device_name(0)
    for cond, vid, first, sim, record in todo:
        out = os.path.join(os.path.expanduser(a.out), cond)
        os.makedirs(out, exist_ok=True)
        mp4 = os.path.join(out, f"{vid}_wan.mp4")
        results_path = os.path.join(out, "results.json")
        results = json.load(open(results_path)) if os.path.exists(results_path) else {}
        reader = imageio.get_reader(sim)
        frames = reader.count_frames()
        reader.close()
        image = Image.open(first).convert("RGB")
        width, height = image.size
        assert [frames, width, height] == [record["settings"][k] for k in ("frames", "width", "height")], vid
        prompt = prompts[vid][cond]
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        video = pipe(prompt=prompt, negative_prompt=NEGATIVE, input_image=image, seed=a.seed,
                     tiled=True, height=height, width=width, num_frames=frames,
                     num_inference_steps=a.steps, cfg_scale=a.cfg)
        seconds = time.time() - start
        save_video(video, mp4 + ".part.mp4", fps=a.fps, quality=7)
        remove_record(mp4)          # if the run stops here, the video has no record and the next run stops at it
        os.replace(mp4 + ".part.mp4", mp4)
        write_record(mp4, record)
        results[vid] = {"prompt": prompt, "first_frame": first, "frames": frames, "width": width, "height": height,
                        "steps": a.steps, "cfg": a.cfg, "seed": a.seed, "fps": a.fps, "gpu": gpu,
                        "seconds": round(seconds, 1),
                        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        json.dump(results, open(results_path, "w"), indent=1, ensure_ascii=False)
        print(time.strftime("%F %T"), cond, vid, f"{seconds:.0f} s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
