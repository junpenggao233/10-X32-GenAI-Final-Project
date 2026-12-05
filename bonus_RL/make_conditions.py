"""Make a list of conditions (first frame + prompt) from one unpacked split folder of the dataset release.

A condition is what Wan2.2-TI2V-5B receives: the first frame of a simulated video and its prompt.
  python make_conditions.py --split_dir <.../robot_sim_videos_train> --n 64 --out conditions/train64
  python make_conditions.py --split_dir <.../robot_sim_videos_test>  --n 0  --out conditions/test50     (0 = all)
With --n > 0 the videos are drawn at random, in proportion to the number of videos per source (MimicGen, LIBERO,
ALOHA groups of manifest.jsonl), at most one camera per simulation episode.
Writes <out>/conditions.csv (id, prompt, first_frame, sim_frames, last_frame, sim_video, source),
<out>/<id>_first.png (frame 0 of the simulated video, resized to --width x --height if needed), <out>/<id>_sim11.jpg
(11 frames of the simulated video at t = 0, 0.5, ..., 5 s as one strip: the ground truth that the graders see next to
the generated frames) and <out>/<id>_last.jpg (the final frame).
"""
import argparse, collections, csv, json, os, random
import imageio
from PIL import Image
from sheets import sim_strip

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--split_dir", required=True)
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--width", type=int, default=832)
ap.add_argument("--height", type=int, default=480)
a = ap.parse_args()

d = os.path.abspath(os.path.expanduser(a.split_dir))
man = [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl")) if l.strip()]
rng = random.Random(a.seed)
if a.n > 0:
    by_src = collections.defaultdict(list)
    for m in man:
        by_src[m.get("source", "unknown")].append(m)
    quota = {s: a.n * len(v) / len(man) for s, v in by_src.items()}
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: quota[s] - take[s], reverse=True)[: a.n - sum(take.values())]:
        take[s] += 1                                   # largest remainders get the leftover places
    chosen = []
    for s in sorted(by_src):
        seen, pool = set(), by_src[s][:]
        rng.shuffle(pool)
        for m in pool:
            if len([c for c in chosen if c.get("source", "unknown") == s]) >= take[s]:
                break
            if m["episode_key"] not in seen:
                seen.add(m["episode_key"]); chosen.append(m)
    man = chosen

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "conditions.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "prompt", "first_frame", "sim_frames", "last_frame", "sim_video", "source"])
    w.writeheader()
    for m in man:
        video = os.path.join(d, m["video"])
        reader = imageio.get_reader(video)
        n = reader.count_frames()
        frame = Image.fromarray(reader.get_data(0)).convert("RGB")
        last = Image.fromarray(reader.get_data(n - 1)).convert("RGB")
        reader.close()
        if frame.size != (a.width, a.height):
            frame = frame.resize((a.width, a.height), Image.BICUBIC)
        frame.save(os.path.join(a.out, m["id"] + "_first.png"))
        last.save(os.path.join(a.out, m["id"] + "_last.jpg"), quality=92)
        sim_strip(video, os.path.join(a.out, m["id"] + "_sim11.jpg"))
        w.writerow({"id": m["id"], "prompt": m["prompt"], "first_frame": m["id"] + "_first.png",
                    "sim_frames": m["id"] + "_sim11.jpg", "last_frame": m["id"] + "_last.jpg", "sim_video": video, "source": m.get("source", "unknown")})
print(len(man), "conditions ->", os.path.join(a.out, "conditions.csv"),
      dict(collections.Counter(m.get("source", "unknown") for m in man)))
