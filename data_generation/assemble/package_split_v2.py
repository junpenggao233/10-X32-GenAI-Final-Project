"""Pack the train / validation / test videos of the midway report (3748 / 100 / 50) into one .tar.gz per split.

Run:
    nice -n 10 python3 package_split_v2.py --report_list report_test50.csv [--root ~/sim_video/data/train_v1]
                                           [--out <root>/split_v2/release] [--dry_run]

Which videos go into each split (midway report, "Data split" and "Baseline results"):
  train : the 3748 rows of split_v2/export/metadata_train.csv
  val   : the 100 rows of split_v2/export/metadata_val.csv
  test  : the 50 simulated videos graded in Table 1 of the report, with the prompts used there (report_test50.csv,
          made from project/sim_render/test50_regrade_v2/videos.csv):
            30 new episodes: the split_v2 test files themselves (same file and prompt, checked by sha256)
            20 = 10 MimicGen baseline episodes x 2 cameras: the renders in ~/sim_video/data/tasks10 that the report
                 graded (checked by sha256). split_v2 also has newer renders of these 10 episodes; they are not packed.

Each archive unpacks to ONE folder, robot_sim_videos_<split>/, with no subfolders:
  README.md
  metadata.csv    video,prompt (video = file name in this folder; the DiffSynth-Studio format)
  manifest.jsonl  one record per video, same order; "video" = file name, "original_video" = path in the source data
  <id>.mp4        every video, named by its clip id
SHA256SUMS.txt (of the archives) and README.md are also written next to the archives.
"""
import argparse, collections, csv, hashlib, json, os, shutil, subprocess

SPLITS = ["train", "val", "test"]
EXPECTED = {"train": 3748, "val": 100, "test": 50}   # midway report, "Data split" paragraph
TOP = "robot_sim_videos"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/sim_video/data/train_v1"))
    ap.add_argument("--report_list", required=True, help="report_test50.csv: id,group,prompt,sim_rel,sim_sha256")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    sv2 = os.path.join(a.root, "split_v2")
    out = a.out or os.path.join(sv2, "release")
    data = os.path.dirname(a.root)   # ~/sim_video/data; sim_rel of the baseline renders is relative to it

    # 1. Manifest lines of split_v2 (these carry the final split labels).
    lines, by_id = {}, {}
    for m in ["manifest_mimicgen.jsonl", "manifest_libero.jsonl", "manifest_aloha.jsonl"]:
        for l in open(os.path.join(sv2, m)):
            if l.strip():
                d = json.loads(l)
                assert d["video"] not in lines and d["id"] not in by_id
                lines[d["video"]] = d
                by_id[d["id"]] = d

    # 2. Items of each split: dict(id, prompt, src (file to pack), record (manifest record), episode, source).
    items = {}
    for s in ["train", "val"]:
        items[s] = []
        for r in read_csv(os.path.join(sv2, "export", f"metadata_{s}.csv")):
            d = lines[r["video"]]
            assert d["split"] == s, f"{r['video']}: manifest split {d['split']} != {s}"
            assert d["prompt"] == r["prompt"], f"{r['video']}: prompt differs from manifest"
            items[s].append(dict(id=d["id"], prompt=r["prompt"], src=os.path.join(a.root, r["video"]), record=d,
                                 episode=d["episode_key"], source=d["source"]))
    items["test"] = []
    for r in read_csv(a.report_list):
        if r["group"] == "new":
            d = by_id[r["id"]]
            assert d["split"] == "test" and d["prompt"] == r["prompt"], f"{r['id']}: not the graded test clip"
            items["test"].append(dict(id=d["id"], prompt=r["prompt"], src=os.path.join(a.root, d["video"]), record=d,
                                      episode=d["episode_key"], source=d["source"], sha=r["sim_sha256"]))
        else:
            # old_<camera>_<task>_demo_0  <->  tasks10/<camera>/<task>_demo_0.mp4, episode mimicgen/<task>_d0/demo_0
            cam, task = r["sim_rel"].split("/")[1], os.path.basename(r["sim_rel"])[: -len("_demo_0.mp4")]
            assert r["id"] == f"old_{cam}_{task}_demo_0"
            ep = f"mimicgen/{task}_d0/demo_0"
            new_renders = [d for d in by_id.values() if d["episode_key"] == ep]
            assert new_renders and all(d["split"] == "test" for d in new_renders), f"{ep} not a test episode"
            rec = dict(id=r["id"], video=r["sim_rel"], prompt=r["prompt"], episode_key=ep, camera=cam, split="test",
                       note="earlier rendering of this MimicGen episode, as graded in the midway report")
            items["test"].append(dict(id=r["id"], prompt=r["prompt"], src=os.path.join(data, r["sim_rel"]), record=rec,
                                      episode=ep, source=new_renders[0]["source"], sha=r["sim_sha256"]))

    # 3. Checks: counts, unique file names, files, graded files unchanged, no episode in two splits.
    ep_split = collections.defaultdict(set)
    for s in SPLITS:
        assert len(items[s]) == EXPECTED[s], f"{s}: {len(items[s])} videos, report says {EXPECTED[s]}"
        assert len({x["id"] for x in items[s]}) == len(items[s]), f"{s}: duplicate id"
        assert all("/" not in x["id"] and x["id"] not in ("metadata", "manifest") for x in items[s])
        for x in items[s]:
            assert os.path.isfile(x["src"]) and os.path.getsize(x["src"]) > 0, f"missing or empty: {x['src']}"
            if "sha" in x:
                assert sha256(x["src"]) == x["sha"], f"{x['id']}: file differs from the graded one"
            ep_split[x["episode"]].add(s)
    both = [k for k, v in ep_split.items() if len(v) > 1]
    assert not both, f"episodes in two splits: {both[:5]}"

    summary = {}
    for s in SPLITS:
        src = collections.Counter(x["source"] for x in items[s])
        nbytes = sum(os.path.getsize(x["src"]) for x in items[s])
        eps = len({x["episode"] for x in items[s]})
        summary[s] = {"videos": len(items[s]), "episodes": eps, "video_bytes": nbytes, "by_source": dict(sorted(src.items()))}
        print(f"{s:5s} videos={len(items[s]):5d} episodes={eps:5d} size={nbytes/1e9:.3f} GB sources={dict(sorted(src.items()))}")
    if a.dry_run:
        return

    # 4. One staging folder per split (videos hard-linked as <id>.mp4), then one tar.gz per split.
    staging = os.path.join(out, "staging")
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    for f in os.listdir(out):   # archives of an earlier layout
        if f.endswith(".tar.gz"):
            os.remove(os.path.join(out, f))
    readme = make_readme(summary)
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(readme)
    for s in SPLITS:
        name = f"{TOP}_{s}"
        stage = os.path.join(staging, name)
        os.makedirs(stage)
        with open(os.path.join(stage, "README.md"), "w") as f:
            f.write(readme)
        with open(os.path.join(stage, "metadata.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["video", "prompt"])
            w.writeheader()
            w.writerows({"video": x["id"] + ".mp4", "prompt": x["prompt"]} for x in items[s])
        with open(os.path.join(stage, "manifest.jsonl"), "w") as f:
            for x in items[s]:
                rec = dict(x["record"])
                rec["original_video"] = rec["video"]
                rec["video"] = x["id"] + ".mp4"
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for x in items[s]:
            dst = os.path.join(stage, x["id"] + ".mp4")
            try:
                os.link(x["src"], dst)
            except OSError:
                shutil.copy2(x["src"], dst)
        tgz = os.path.join(out, f"{name}.tar.gz")
        print("packing", tgz, flush=True)
        subprocess.run(["tar", "-czf", tgz, "--owner=0", "--group=0", "--numeric-owner", "--hard-dereference",
                        "-C", staging, name], check=True)
    with open(os.path.join(out, "SHA256SUMS.txt"), "w") as f:
        for s in SPLITS:
            n = f"{TOP}_{s}.tar.gz"
            f.write(f"{sha256(os.path.join(out, n))}  {n}\n")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(open(os.path.join(out, "SHA256SUMS.txt")).read())


def make_readme(t):
    L = ["# Robot simulation videos: train / validation / test split of the midway report", "",
         "Simulated robot manipulation videos (MimicGen, LIBERO and ALOHA demonstrations, run and rendered in MuJoCo).",
         "Every video: 832 x 480 pixels, 24 frames per second, 121 frames (5.0 s).", "",
         "| Archive | Split | Videos | Episodes | Size of the videos |", "|---|---|---|---|---|"]
    for s in SPLITS:
        L.append(f"| {TOP}_{s}.tar.gz | {s} | {t[s]['videos']} | {t[s]['episodes']} | {t[s]['video_bytes']/1e6:.0f} MB |")
    L += ["", "No simulation episode appears in more than one split.",
          "The test split is the 50 videos graded in Table 1 of the midway report, with the prompts used there.", "",
          "## Unpack", "", "```", "sha256sum -c SHA256SUMS.txt   # optional: check the downloads first",
          f"tar -xzf {TOP}_train.tar.gz", f"tar -xzf {TOP}_val.tar.gz", f"tar -xzf {TOP}_test.tar.gz", "```", "",
          "Each archive gives one folder with no subfolders:", "", "```", f"{TOP}_train/   (same for _val, _test)",
          "  README.md", "  metadata.csv     video,prompt  (video = file name in this folder)",
          "  manifest.jsonl   one record per video, same order (id, source, task, camera, episode_key, prompt,",
          "                   original_video = path in the source data)", "  <id>.mp4         the videos", "```", "",
          "metadata.csv uses the DiffSynth-Studio format, so the folder can be passed as the dataset base path.", "",
          "## Videos per source", "", "| Source | " + " | ".join(SPLITS) + " |", "|---|---|---|---|"]
    for k in sorted({k for s in SPLITS for k in t[s]["by_source"]}):
        L.append(f"| {k} | " + " | ".join(str(t[s]["by_source"].get(k, 0)) for s in SPLITS) + " |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
