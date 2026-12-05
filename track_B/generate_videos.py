"""Test videos of Wan2.2-TI2V-5B with a trained LoRA file, or with the LoRA layers switched off, with exactly the
sampling of the baseline (../baseline/wan_batch.py): DiffSynth's WanVideoPipeline in bfloat16, the default negative
prompt, seed 0, 50 steps, guidance scale 5, 121 frames at 832 x 480, tiled VAE, saved at 24 frames per second with
quality 7.

Inputs: a conditions file, a CSV with the columns id, prompt and first_frame (an image path relative to the CSV's
folder). The default is ~/sim_video/grpo/conditions/test50_baseline_frames/conditions.csv: the 50 test ids with the
first-frame images and prompts of the baseline videos. These files are data and are kept outside the code folder;
../bonus_RL/make_conditions.py writes such a file from a split folder of the dataset.

Output per id in --out: <id>_wan.mp4 and its record <id>_wan.json. The record holds the sha256 of the LoRA file (null:
LoRA switched off), of the prompt text, of the first-frame file and of the negative prompt, the sampling settings, the
sha256 of the video and the seconds. Before the model is loaded, every id is checked:
  - no video and no record: the video is made;
  - the record matches all of these values and the video file has the recorded sha256: the video is kept (so a
    stopped call continues where it stopped);
  - anything else: the call stops with an error that names the videos, unless --overwrite is given.

    python generate_videos.py --lora RUN/lora_ema_it7496.safetensors --out <folder>
    python generate_videos.py --no_lora --out <folder> --ids <id 1>,<id 2>        # LoRA off: the baseline videos
"""
import argparse, csv, hashlib, json, os, time

import torch
from PIL import Image

import wan_common as W
from flow_matching import file_sha256

CONDITIONS = os.path.expanduser("~/sim_video/grpo/conditions/test50_baseline_frames/conditions.csv")
SAMPLING = {"steps": 50, "cfg_scale": 5.0, "seed": 0, "frames": 121, "fps": 24, "quality": 7, "tiled": True}


def read_conditions(path, ids):
    """[(id, prompt, first-frame path)] of the conditions file, only the given ids (all if ids is empty)."""
    with open(path, newline="") as f:
        rows = [(r["id"], r["prompt"], os.path.join(os.path.dirname(os.path.abspath(path)), r["first_frame"]))
                for r in csv.DictReader(f)]
    missing = set(ids) - {r[0] for r in rows}
    if missing:
        raise SystemExit(f"ids not in {path}: {sorted(missing)}")
    return [r for r in rows if not ids or r[0] in ids]


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def existing(video, record, expected):
    """"new" (no video, no record), "same" (record matches `expected`, video has the recorded sha256), or the reason
    why the existing files do not match."""
    if not os.path.exists(video) and not os.path.exists(record):
        return "new"
    if not (os.path.isfile(video) and os.path.isfile(record)):
        return "video or record missing"
    try:
        r = json.load(open(record))
    except ValueError:
        return "record unreadable"
    differ = [k for k, v in expected.items() if r.get(k) != v]
    if differ:
        return f"record differs in {differ}"
    return "same" if r.get("video_sha256") == file_sha256(video) else "video file differs from its record"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora", help="LoRA file (for the reported model: the EMA file of the last step)")
    p.add_argument("--no_lora", action="store_true", help="LoRA layers switched off (the frozen model)")
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", default=CONDITIONS)
    p.add_argument("--ids", default="", help="comma-separated subset of the ids (default: all)")
    p.add_argument("--overwrite", action="store_true", help="replace existing videos whose record does not match")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--min_gpu_free_mb", type=float, default=40000)
    a = p.parse_args()
    if bool(a.lora) == a.no_lora:
        p.error("give either --lora or --no_lora")
    torch.set_num_threads(a.threads)
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    lora = None if a.no_lora else os.path.abspath(os.path.expanduser(a.lora))
    lora_sha = None if lora is None else file_sha256(lora)
    jobs, mismatches = [], {}
    for vid, prompt, first in read_conditions(a.conditions, [i for i in a.ids.split(",") if i]):
        paths = os.path.join(out, f"{vid}_wan.mp4"), os.path.join(out, f"{vid}_wan.json")
        expected = {"lora_sha256": lora_sha, "prompt_sha256": text_sha256(prompt), "first_frame_sha256": file_sha256(first),
                    "negative_prompt_sha256": text_sha256(W.NEGATIVE), **SAMPLING}
        state = existing(*paths, expected)
        if state == "same":
            print(f"{vid}: made before with the same LoRA file, inputs and settings; kept", flush=True)
            continue
        if state != "new":
            mismatches[vid] = state
        jobs.append((vid, prompt, first, paths, expected))
    if mismatches and not a.overwrite:
        raise SystemExit(f"existing videos do not match the current LoRA file, inputs or settings (use --overwrite "
                         f"to replace them): {mismatches}")

    W.wait_for_resources(a.min_gpu_free_mb)
    from diffsynth.utils.data import save_video
    pipe = W.load_pipe("cuda", torch.bfloat16)
    layers = W.add_lora(pipe.dit, a.rank)
    if lora is not None:
        W.load_lora(layers, lora)                  # refuses files with other layers, other keys or non-finite values
    W.set_lora(layers, lora is not None)

    for vid, prompt, first, (video_path, record_path), expected in jobs:
        image = Image.open(first).convert("RGB")
        t0 = time.time()
        frames = pipe(prompt=prompt, negative_prompt=W.NEGATIVE, input_image=image, seed=SAMPLING["seed"],
                      tiled=SAMPLING["tiled"], height=image.size[1], width=image.size[0], num_frames=SAMPLING["frames"],
                      num_inference_steps=SAMPLING["steps"], cfg_scale=SAMPLING["cfg_scale"])
        seconds = time.time() - t0
        save_video(frames, video_path + ".part.mp4", fps=SAMPLING["fps"], quality=SAMPLING["quality"])
        record = {"id": vid, "lora_file": lora, **expected, "width": image.size[0], "height": image.size[1],
                  "video_sha256": file_sha256(video_path + ".part.mp4"), "seconds": round(seconds, 1),
                  "gpu": torch.cuda.get_device_name(0)}
        with open(record_path + ".tmp", "w") as f:
            json.dump(record, f, indent=1)
        os.replace(video_path + ".part.mp4", video_path)            # video first, record last
        os.replace(record_path + ".tmp", record_path)
        print(f"{vid}: {seconds:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
