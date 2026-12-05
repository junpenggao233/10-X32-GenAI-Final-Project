"""Render MimicGen demos as 5-s clips with simclip v2 and write schema-2 manifest lines (MimicGen part of train_v1).

One EPISODE = one demo rendered with one or more cameras; it is accepted only if every camera gives a valid line
(render without error, manifest_line_v2 accepts the claims). A rejected episode leaves no files behind.

Window rule (tasks other than Stack; Stack demos are 4-7 s long and always end at the last state):
    1. Default: the clip ends at the last recorded state (task success) and covers the last 5 s.
    2. If that window has no gripper contact with any free object (simclip v2 contacts, dist <= 1 mm) and no
       non-robot joint changes by more than 0.01 (rad or m) between its first and last state, the clip ends 1.0 s
       after the last state with gripper contact in the episode (end_s = min(duration, t_contact_last + 1.0)).
    The rule is checked on the recorded states at 20 Hz (no rendering).

IDs: mimicgen_<task>_<file>_<demo>_<camera>; outputs in <root>/mimicgen/<camera>/. Sources: "mimicgen_stack" (Stack)
and "mimicgen_other" (the 9 other tasks). Demos 900-999 are held out and refused.

Modes (MUJOCO_GL=egl nice -n 10):
    --jobs jobs.json                 one episode per job (its camera); lines replace same-id lines in --manifest
    --full --worker K --workers N    worker K of N runs its share of the pools in jobs_full.json, replacing rejected
                                     episodes by spares (jobs_spares.json, then any unused index 0-899); lines go
                                     to parts/manifest_part<K>.jsonl (resumable), results to parts/worker<K>.log
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

import h5py
import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simclip"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simclip  # noqa: E402  (v2)
import mimicgen_prompts  # noqa: E402

assert getattr(simclip, "SCHEMA_VERSION", 1) == 2, "simclip v2 required"
DATA = os.path.expanduser("~/sim_video/data/mimicgen")
HERE = os.path.dirname(os.path.abspath(__file__))
HOLDOUT = range(900, 1000)
CLIP_S = (simclip.FRAMES - 1) / simclip.FPS
CAMERAS = ("threequarter", "agentview")
SCENE_TEXT = {
    "threequarter": "A white robot arm on a black stand works at a white table in a gray room with a wooden floor. "
                    "The camera is fixed at the front right of the table.",
    "agentview": "A white robot arm reaches over a white table in a gray room with a wooden floor. "
                 "The camera is fixed in front of the table and looks down at it.",
}
MIN_RAM_GB, MIN_GPU_GB = 20.0, 4.0


def source_of(task):
    return "mimicgen_stack" if task == "stack" else "mimicgen_other"


def hdf5_path(task, file):
    return os.path.join(DATA, "source", f"{task}.hdf5") if file == "source" else \
        os.path.join(DATA, "core", f"{task}_{file}.hdf5")


def clip_id_of(task, file, demo, camera):
    return f"mimicgen_{task}_{file}_{demo}_{camera}".lower()


# ----------------------------------------------------------------------------------------------- window and geometry
def scan_states(model, qpos):
    """Per recorded state: does a gripper body touch any free object (v2 rule); values of the non-robot joints."""
    data = mujoco.MjData(model)
    idx = simclip.scene_index(model)
    contact = np.zeros(len(qpos), bool)
    art = np.zeros((len(qpos), len(idx["arts"])))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        contact[i] = bool(simclip.frame_contacts(model, data, idx)["touch"])
        for k, (j, _) in enumerate(idx["arts"]):
            art[i, k] = data.qpos[model.jnt_qposadr[j]]
    return contact, art


def choose_end_s(task, model, qpos, hz):
    """(end_s or None, rule string). None = the last recorded state."""
    duration = (len(qpos) - 1) / hz
    if task == "stack":
        return None, "last5s"
    contact, art = scan_states(model, qpos)
    i0 = max(0, int(np.ceil((duration - CLIP_S) * hz)))
    has_contact = bool(contact[i0:].any())
    has_art = bool(art.shape[1]) and bool((np.abs(art[-1] - art[i0]) > 0.01).any())
    if has_contact or has_art:
        return None, "last5s"
    idx = np.flatnonzero(contact)
    if len(idx) == 0:
        return None, "last5s_no_contact_anywhere"
    end = min(duration, idx[-1] / hz + 1.0)
    return end, f"last_contact_plus_1s(end_s={end:.2f})"


def body_positions(model, qpos, hz, meta):
    """World positions (m) of every non-robot body at the clip's first and last frame (recorded state index from
    ID.json frames.source_index, so settled-start padding is respected)."""
    data = mujoco.MjData(model)
    quats = simclip.quaternion_slices(model)
    out = {}
    for which, k in (("start", 0), ("end", -1)):
        s = float(meta["frames"]["source_index"][k])
        data.qpos[:] = simclip.qpos_at(qpos, s / hz, hz, quats)
        mujoco.mj_forward(model, data)
        for b in range(1, model.nbody):
            name = simclip.body_name(model, b)
            if not name.startswith(simclip.ROBOT_PREFIXES):
                out.setdefault(name, {})[which] = [round(float(v), 5) for v in data.xpos[b]]
    return out


# ----------------------------------------------------------------------------------------------- one episode
def clip_files(root, camera, cid):
    d = os.path.join(root, "mimicgen", camera)
    return [os.path.join(d, cid + s) for s in (".mp4", "_first.png", "_sheet.png", ".json")]


def run_episode(task, file, demo, cameras, root, split="train", episode_key=None):
    """Render all cameras of one demo and build their manifest lines. Returns (lines, info); lines is None if the
    episode is rejected (its files are removed)."""
    if file != "source" and int(demo.split("_")[1]) in HOLDOUT:
        raise ValueError(f"{demo} is held out for validation")
    episode_key = episode_key or f"mimicgen/{task}_{file}/{demo}"
    path = hdf5_path(task, file)
    info = {"task": task, "file": file, "demo": demo, "episode_key": episode_key, "clips": []}
    t0 = time.time()
    with h5py.File(path, "r") as f:
        hz = simclip.control_hz_from_env_args(f["data"].attrs["env_args"])
        xml = f["data"][demo].attrs["model_file"]
        states = f["data"][demo]["states"][:]
    model = simclip.load_model(xml)
    qpos = states[:, 1:1 + model.nq]
    end_s, rule = choose_end_s(task, model, qpos, hz)
    info.update(rule=rule, episode_s=round((len(states) - 1) / hz, 3), time_scan_s=round(time.time() - t0, 2))
    lines, made = [], []
    try:
        for cam in cameras:
            cid = clip_id_of(task, file, demo, cam)
            t1 = time.time()
            made.append((cam, cid))
            simclip.render_clip(xml, states, hz, cam, os.path.join(root, "mimicgen", cam), cid, end_s=end_s)
            with open(os.path.join(root, "mimicgen", cam, cid + ".json")) as fh:
                meta = json.load(fh)
            meta["bodies"] = body_positions(model, qpos, hz, meta)
            action, claims, expected, notes = mimicgen_prompts.TEMPLATES[task](meta["facts"], meta)
            line = simclip.manifest_line_v2(
                root, f"mimicgen/{cam}/{cid}.mp4", source_of(task), task, episode_key, split, cam, SCENE_TEXT[cam],
                action, claims, prompt_made_by=f"template:{task}_v2",
                extra={"file": file, "demo": demo, "hdf5": os.path.relpath(path, DATA),
                       "episode_s": info["episode_s"], "window_rule": rule, "template_expected": expected,
                       "template_notes": notes})
            lines.append(line)
            fa = meta["facts"]
            info["clips"].append({"id": cid, "expected": expected, "notes": notes, "action": action,
                                  "time_render_s": round(time.time() - t1, 2),
                                  "min_contact_dist_mm": fa["min_contact_dist_mm"],
                                  "penetration_frames": len(fa["penetration_frames"])})
    except Exception as e:  # noqa: BLE001  (any failure rejects the whole episode)
        for cam, cid in made:
            for p in clip_files(root, cam, cid):
                if os.path.exists(p):
                    os.remove(p)
        info["error"] = f"{type(e).__name__}: {e}"[:600]
        info["traceback"] = traceback.format_exc()[-1500:]
        return None, info
    info["time_total_s"] = round(time.time() - t0, 2)
    return lines, info


# ----------------------------------------------------------------------------------------------- manifest files
def replace_lines(path, new_lines):
    """Replace lines with the same id, or append; locked (several processes may share the file)."""
    ids = {l["id"] for l in new_lines}
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        keep = [l for l in fh.read().splitlines() if l.strip() and json.loads(l).get("id") not in ids]
        keep += [json.dumps(l) for l in new_lines]
        fh.seek(0)
        fh.truncate()
        fh.write("\n".join(keep) + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def append_lines(path, new_lines):
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        for l in new_lines:
            fh.write(json.dumps(l) + "\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)


# ----------------------------------------------------------------------------------------------- memory guard
def ram_available_gb():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    return 0.0


def gpu_free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return min(float(x) for x in out.split()) / 1024
    except Exception:  # noqa: BLE001
        return 0.0


def memory_guard(log):
    """Wait while available RAM < MIN_RAM_GB or free GPU memory < MIN_GPU_GB (checked every 30 s)."""
    while True:
        ram, gpu = ram_available_gb(), gpu_free_gb()
        if ram >= MIN_RAM_GB and gpu >= MIN_GPU_GB:
            return
        log({"memory_guard_wait": True, "ram_available_gb": round(ram, 1), "gpu_free_gb": round(gpu, 1)})
        time.sleep(30)


# ----------------------------------------------------------------------------------------------- full run
def pools_from(jobs_full, jobs_spares):
    """{(task, file): {"main": [demo...], "spares": [demo...]}} in job-file order."""
    pools = {}
    for name, jobs in (("main", jobs_full), ("spares", jobs_spares)):
        for j in jobs:
            p = pools.setdefault((j["task"], j["file"]), {"main": [], "spares": []})
            if j["demo"] not in p[name]:
                p[name].append(j["demo"])
    for (task, file), p in pools.items():  # after the listed spares: every other index 0-899, evenly interleaved
        used = set(p["main"]) | set(p["spares"])
        rest = [f"demo_{i}" for i in range(0, 900) if f"demo_{i}" not in used]
        order = np.argsort([(int(d[5:]) * 7919) % 900 for d in rest], kind="stable")
        p["extra"] = [rest[i] for i in order]
    return pools


def run_full(worker, workers, root, parts_dir):
    with open(os.path.join(HERE, "jobs_full.json")) as fh:
        jobs_full = json.load(fh)
    with open(os.path.join(HERE, "jobs_spares.json")) as fh:
        jobs_spares = json.load(fh)
    pools = pools_from(jobs_full, jobs_spares)
    keys = sorted(pools, key=lambda k: (k[0] != "stack", k))  # stack_d0, stack_d1, then the 9 tasks
    mine = [k for i, k in enumerate(keys) if i % workers == worker]
    os.makedirs(parts_dir, exist_ok=True)
    part = os.path.join(parts_dir, f"manifest_part{worker}.jsonl")
    logf = os.path.join(parts_dir, f"worker{worker}.log")

    def log(obj):
        obj["time"] = time.strftime("%H:%M:%S")
        with open(logf, "a") as fh:
            fh.write(json.dumps(obj) + "\n")

    done = {}
    if os.path.exists(part):
        with open(part) as fh:
            for l in fh:
                if l.strip():
                    d = json.loads(l)
                    done.setdefault(d["episode_key"], set()).add(d["camera"])
    log({"start": True, "worker": worker, "pools": [list(k) for k in mine]})
    for task, file in mine:
        p = pools[(task, file)]
        need = len(p["main"])
        accepted = sum(1 for k, cams in done.items() if k.startswith(f"mimicgen/{task}_{file}/")
                       and cams >= set(CAMERAS))
        for kind in ("main", "spares", "extra"):
            for demo in p[kind]:
                if accepted >= need:
                    break
                key = f"mimicgen/{task}_{file}/{demo}"
                if key in done:
                    continue
                memory_guard(log)
                lines, info = run_episode(task, file, demo, CAMERAS, root, "train", key)
                info["kind"] = kind
                if lines is not None:
                    append_lines(part, lines)
                    done[key] = set(CAMERAS)
                    accepted += 1
                    info["accepted"] = True
                else:
                    info["accepted"] = False
                    done[key] = set()
                log(info)
        log({"pool_done": [task, file], "accepted": accepted, "need": need})
    log({"finished": True})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs")
    p.add_argument("--full", action="store_true")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--root", default="~/sim_video/data/train_v1")
    p.add_argument("--manifest", default="manifest_mimicgen.jsonl")
    p.add_argument("--parts_dir", default=os.path.join(HERE, "parts"))
    a = p.parse_args()
    root = os.path.expanduser(a.root)
    if a.full:
        run_full(a.worker, a.workers, root, a.parts_dir)
        return
    with open(a.jobs) as fh:
        jobs = json.load(fh)
    for j in jobs:
        lines, info = run_episode(j["task"], j["file"], j["demo"], [j["camera"]], root, j.get("split", "train"),
                                  j.get("episode_key"))
        if lines is not None:
            replace_lines(os.path.join(root, a.manifest), lines)
        info.pop("traceback", None) if lines is not None else None
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
