"""Image-to-video with Wan2.2-TI2V-5B for every clip of a rendered dataset folder.

For each row of DATA/CAMERA/metadata.csv (video,prompt), the first frame NAME_first.png and the
prompt go into Wan2.2-TI2V-5B; the output has the same size and length as the simulator clip.

Outputs, in DATA/CAMERA/wan/:
    NAME_wan.mp4       Wan's video (24 fps)
    NAME_compare.mp4   simulator clip (left) and Wan's video (right), same frames side by side
    results.json       settings and time per clip

Usage:
    python wan_batch.py --data ~/sim_video/data/tasks10 --cameras threequarter,agentview
"""
import argparse
import csv
import json
import os
import time

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video

MODEL_DIR = os.environ.get("WAN_MODEL_DIR", os.path.expanduser("~/sim_video/models/Wan-AI/Wan2.2-TI2V-5B"))
NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def label(frame, text):
    im = Image.fromarray(frame)
    ImageDraw.Draw(im).text((10, 10), text, fill=(255, 255, 0))
    return np.asarray(im)


def side_by_side(sim_mp4, wan_frames, out_mp4, fps):
    reader = imageio.get_reader(sim_mp4)
    sim = [reader.get_data(i) for i in range(reader.count_frames())]
    reader.close()
    n = min(len(sim), len(wan_frames))
    writer = imageio.get_writer(out_mp4, fps=fps, codec="libx264", macro_block_size=16,
                                ffmpeg_params=["-crf", "18"])
    for i in range(n):
        left = label(sim[i], f"simulation  frame {i}")
        right = label(np.asarray(wan_frames[i].convert("RGB")), f"Wan2.2-TI2V-5B  frame {i}")
        writer.append_data(np.concatenate([left, right], axis=1))
    writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--cameras", default="threequarter,agentview")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    data_root = os.path.expanduser(a.data)

    shards = [f"{MODEL_DIR}/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=f"{MODEL_DIR}/models_t5_umt5-xxl-enc-bf16.pth"),
                       ModelConfig(path=shards),
                       ModelConfig(path=f"{MODEL_DIR}/Wan2.2_VAE.pth")],
        tokenizer_config=ModelConfig(path=f"{MODEL_DIR}/google/umt5-xxl"),
    )
    for camera in a.cameras.split(","):
        folder = os.path.join(data_root, camera)
        out = os.path.join(folder, "wan")
        os.makedirs(out, exist_ok=True)
        results_path = os.path.join(out, "results.json")
        results = json.load(open(results_path)) if os.path.exists(results_path) else {}
        for row in csv.DictReader(open(os.path.join(folder, "metadata.csv"))):
            name = os.path.splitext(row["video"])[0]
            sim_mp4 = os.path.join(folder, row["video"])
            reader = imageio.get_reader(sim_mp4)
            frames = reader.count_frames()
            reader.close()
            image = Image.open(os.path.join(folder, name + "_first.png")).convert("RGB")
            width, height = image.size
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            video = pipe(prompt=row["prompt"], negative_prompt=NEGATIVE, input_image=image, seed=a.seed,
                         tiled=True, height=height, width=width, num_frames=frames,
                         num_inference_steps=a.steps, cfg_scale=a.cfg)
            seconds = time.time() - start
            save_video(video, os.path.join(out, name + "_wan.mp4"), fps=a.fps, quality=7)
            side_by_side(sim_mp4, video, os.path.join(out, name + "_compare.mp4"), a.fps)
            results[name] = {"prompt": row["prompt"], "frames": frames, "width": width, "height": height,
                             "steps": a.steps, "cfg": a.cfg, "seed": a.seed, "seconds": round(seconds, 1),
                             "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
            json.dump(results, open(results_path, "w"), indent=1, ensure_ascii=False)
            print(camera, name, f"{seconds:.0f} s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
