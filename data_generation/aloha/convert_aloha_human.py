"""Convert human-teleoperated ALOHA episodes (HF dataset lerobot/aloha_sim_transfer_cube_human, LeRobot v3.0: 50
episodes x 400 frames, 50 fps, 'top' camera 640x480 AV1) into clips in the simclip format, without state (facts null).

Window rule (from the 14 recorded joint values; gripper values are normalized: about 0.2 closed and empty, about 0.6
holding the cube, about 0.95 open):
    t_grasp   = first time the right gripper state drops below 0.75 after it was open (> 0.8): closing on the cube
    t_handover= first time the left gripper ACTION drops below 0.5 after the left gripper state was open (> 0.8)
    t_release = first time after t_handover that the right gripper state rises above 0.8 (it lets go)
    end_s = min(T, t_grasp + 4.5), start = end_s - 5 (T = 7.98 s, the last frame); keep the window only if
    t_grasp >= start + 0.5 and t_release <= end_s - 0.5 (same rule as the scripted clips).
Frames: for each video time t_k = start + k/24 (k = 0..120) take the 50-fps frame round(50 t_k) (frame 0 if t_k < 0);
scale 640x480 -> 832x624 (bicubic) and center-crop rows 72..551 -> 832x480; encode like simclip (libx264, crf 18,
yuv420p, 24 fps). Also writes ID_first.png, ID_sheet.png and ID.json.

Usage:
    nice -n 10 ~/sim_video/.venv/bin/python convert_aloha_human.py --episodes 0
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import imageio
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simclip"))
import simclip  # noqa: E402  (version 2: constants, contact_sheet)

assert simclip.SCHEMA_VERSION == 2, simclip.__file__

ROOT = os.path.expanduser("~/sim_video/data/train_v1")
DATA = os.path.expanduser("~/sim_video/data/aloha/hf_human/aloha_sim_transfer_cube_human")
REVISION = "6a43d500f101255823a9d2b9dc244eeb01a2cd31"
FPS_SRC = 50.0
W_SRC, H_SRC = 640, 480
W_UP, H_UP = 832, 624
CROP_TOP = (H_UP - simclip.HEIGHT) // 2  # 72


def load_table():
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(DATA, "data/chunk-*/*.parquet")))])
    eps = pd.read_parquet(os.path.join(DATA, "meta/episodes/chunk-000/file-000.parquet"))
    return data, eps


def first_after(cond, start):
    idx = np.nonzero(cond[start:])[0]
    return int(start + idx[0]) if len(idx) else None


def events_from_joints(state, action):
    R, L, aL = state[:, 13], state[:, 6], action[:, 6]
    r_open = first_after(R > 0.8, 0)
    k_grasp = first_after(R < 0.75, r_open) if r_open is not None else None
    l_open = first_after(L > 0.8, 0)
    k_hand = first_after(aL < 0.5, l_open) if l_open is not None else None
    k_rel = first_after(R > 0.8, k_hand) if k_hand is not None else None
    t = lambda k: None if k is None else k / FPS_SRC
    return {"t_right_open": t(r_open), "t_grasp": t(k_grasp), "t_left_open": t(l_open), "t_handover": t(k_hand),
            "t_release": t(k_rel)}


def choose_window(ev, n):
    if ev["t_grasp"] is None or ev["t_release"] is None:
        return None
    T = (n - 1) / FPS_SRC
    end = min(T, ev["t_grasp"] + 4.5)
    start = end - (simclip.FRAMES - 1) / simclip.FPS
    ok = ev["t_grasp"] >= start + 0.5 - 1e-9 and ev["t_release"] <= end - 0.5 + 1e-9
    ev.update({"window_start_s": round(start, 3), "window_end_s": round(end, 3), "window_ok": bool(ok)})
    return (start, end) if ok else None


def decode_episode(mp4, t0, n):
    """n RGB frames (H_SRC, W_SRC, 3) of the concatenated video starting at time t0 (s)."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-ss", f"{t0:.4f}", "-i", mp4, "-frames:v", str(n),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H_SRC, W_SRC, 3)
    assert len(frames) == n, (len(frames), n)
    return frames


def scale_crop(frame):
    im = Image.fromarray(frame).resize((W_UP, H_UP), Image.BICUBIC)
    return np.asarray(im)[CROP_TOP:CROP_TOP + simclip.HEIGHT]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    a = p.parse_args()
    data, eps = load_table()
    out = os.path.join(ROOT, "aloha", "top")
    os.makedirs(out, exist_ok=True)
    for e in a.episodes:
        t_start = time.time()
        row = eps[eps.episode_index == e].iloc[0]
        d = data[data.episode_index == e].sort_values("frame_index")
        state, action = np.stack(d["observation.state"].values), np.stack(d["action"].values)
        n = len(d)
        assert n == int(row["length"]) and np.allclose(d["timestamp"].values, np.arange(n) / FPS_SRC, atol=1e-4)
        ev = events_from_joints(state, action)
        win = choose_window(ev, n)
        if win is None:
            print(f"human {e}: skipped (window rule not met) {ev}", flush=True)
            continue
        start, end = win
        mp4 = os.path.join(DATA, "videos/observation.images.top/chunk-{:03d}/file-{:03d}.mp4".format(
            int(row["videos/observation.images.top/chunk_index"]), int(row["videos/observation.images.top/file_index"])))
        t0 = float(row["videos/observation.images.top/from_timestamp"])
        src = decode_episode(mp4, t0, n)
        idx = [min(n - 1, max(0, int(round((start + k / simclip.FPS) * FPS_SRC)))) for k in range(simclip.FRAMES)]
        cid = f"aloha_transfer_cube_human_{e:03d}_top"
        final = {k: os.path.join(out, cid + s) for k, s in
                 (("mp4", ".mp4"), ("first", "_first.png"), ("sheet", "_sheet.png"), ("json", ".json"))}
        tmp = {k: os.path.join(out, f".tmp{os.getpid()}_" + os.path.basename(v)) for k, v in final.items()}
        writer = imageio.get_writer(tmp["mp4"], fps=simclip.FPS, codec="libx264", macro_block_size=16,
                                    ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"])
        frames = []
        for i in idx:
            f = scale_crop(src[i])
            writer.append_data(f)
            frames.append(f)
        writer.close()
        reader = imageio.get_reader(tmp["mp4"])  # as simclip v2: frame 0 decoded from the mp4, 121 frames checked
        try:
            n_dec, first = reader.count_frames(), reader.get_data(0)
        finally:
            reader.close()
        assert n_dec == simclip.FRAMES, n_dec
        imageio.imwrite(tmp["first"], first)
        simclip.contact_sheet(frames, tmp["sheet"])
        meta = {"schema_version": simclip.SCHEMA_VERSION, "renderer": "convert_aloha_human.py (no simulation)",
                "id": cid,
                "video": {"fps": simclip.FPS, "frames": simclip.FRAMES, "width": simclip.WIDTH,
                          "height": simclip.HEIGHT, "camera": "top", "file": cid + ".mp4",
                          "first_png": "frame 0 decoded from the .mp4 (the training conditioning image)"},
                "episode": {"num_states": n, "control_hz": FPS_SRC, "clip_start_s": round(start, 4),
                            "clip_end_s": round(end, 4)},
                "facts": None,
                "aloha": {"source": "aloha_human", "task": "transfer_cube", "episode": e,
                          "hf_dataset": "lerobot/aloha_sim_transfer_cube_human", "hf_revision": REVISION,
                          "video_file": os.path.relpath(mp4, DATA), "video_from_timestamp": t0,
                          "source_frame_index": idx, "events": ev,
                          "resize": "640x480 -> 832x624 bicubic, center crop rows 72..551",
                          "window_rule": "end_s = min(T, t_grasp + 4.5); grasp and release >= 0.5 s inside"}}
        with open(tmp["json"], "w") as fh:
            json.dump(meta, fh)
        for k in ("mp4", "first", "sheet", "json"):  # JSON last: its presence means the clip is complete
            os.replace(tmp[k], final[k])
        print(f"{cid}: start {start:.3f} s, end {end:.3f} s, events {ev} ({time.time() - t_start:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
