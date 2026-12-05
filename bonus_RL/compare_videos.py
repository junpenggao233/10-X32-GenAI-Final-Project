"""Pixel difference between the videos of one folder and the videos with the same file names in a second folder.

  python compare_videos.py <folder with new videos> <folder with reference videos>
Used before the test-set step: the frozen model (LoRA layers switched off) generates a few test conditions, and
these videos are compared with the baseline videos of the report (same settings).
Prints per video: number of frames, mean and maximum absolute difference over all pixels (range 0-255), and the mean
absolute difference of the first and of the last frame. 0 everywhere means the same video.
"""
import glob, os, sys
import numpy as np
from sheets import read_frames

new, ref = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(new, "*.mp4")))
print(f"frozen check: {len(files)} videos in {new}, reference videos in {ref}", flush=True)
for p in files:
    q = os.path.join(ref, os.path.basename(p))
    if not os.path.isfile(q):
        print(f"frozen check: {os.path.basename(p)[:60]}: no reference video", flush=True)
        continue
    f, g = np.stack(read_frames(p)[0]).astype(np.float32), np.stack(read_frames(q)[0]).astype(np.float32)
    if f.shape != g.shape:
        print(f"frozen check: {os.path.basename(p)[:60]}: shapes differ, {f.shape} and {g.shape}", flush=True)
        continue
    d = np.abs(f - g)
    print(f"frozen check: {os.path.basename(p)[:60]}: {len(f)} frames, mean abs difference {d.mean():.3f}, max {d.max():.0f}, "
          f"first frame {d[0].mean():.3f}, last frame {d[-1].mean():.3f} (of 255)", flush=True)
print("frozen check: done", flush=True)
