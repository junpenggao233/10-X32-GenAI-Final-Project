"""Render LIBERO clips with simclip v2 and build their schema-2 manifest lines.

Usage: MUJOCO_GL=egl nice -n 10 python render_libero.py JOBS.json [--shard 0 --nshards 2] [--log NAME]
JOBS.json: [{"file": "libero_90/X_demo.hdf5", "demo": "demo_3", "camera": "threequarter"}, ...]
    "file" is relative to ~/sim_video/data/libero/hdf5 (or libero_inspect).
Settings per scene family (cameras_libero.json): our threequarter camera (side, fwd, up, offset; libero_cameras.py)
and LIBERO's agentview (agentview_fovy for study scenes). Prompts: scene_texts.json[<family>|<camera>] + the action
text of the task (task_prompts.json: instruction with colour fixes, present tense; "The robot arm is still at first,
then ..." when facts.pad_start_s > 0.5). Claims: task_prompts.json (v2 schema, from the BDDL goal).

simclip v2 does the settled start on the full recorded states (states before all in-view objects rest are never
shown; padding with a moving arm raises ValueError). Our clean-cut rule is checked again per clip: when the clip
starts after the episode start, the first gripper contact and the first object/joint motion (measured after the
initial settling) must come at least MARGIN_S after the clip start.

Each clip appends one JSON line to ~/sim_video/data/libero/<log>.jsonl:
    {"id", "job", "ok", "error", "line" (the manifest line, visual_review null), "render_s", ...}
make_manifest.py builds manifest_libero.jsonl from these logs and the visual reviews.
ID = libero_<suite>_<task-slug>_<demo>_<camera>
"""
import argparse
import json
import os
import subprocess
import time
import traceback

import h5py
import mujoco
import numpy as np

import libero_common as lc
import libero_cameras as lcam
import simclip

ROBOT_START = ("robot0_", "gripper0_", "mount0_")          # = simclip v2 defaults (robosuite names)
GRIPPER_START = ("gripper0_", "robot0_right_hand")
ROBOT_PREFIXES = ROBOT_START          # name used by events_stats.py
CONTACT_DIST = 0.001                 # m; a contact counts only at signed distance <= 1 mm (as in simclip v2)
SUPPORT_WORDS = ("table", "floor")   # bodies that everything rests on; contact with them is not an event
MOVE_M = 0.01                        # object displacement that counts as "moved" (m)
JOINT_CHANGE = 0.01                  # articulation change that counts as "moved" (rad or m)
MARGIN_S = 0.5                       # clean cut: first contact/motion >= clip start + MARGIN_S
SETTLE_MAX_STATES = 10               # our settling rule for the events (selection); v2 does its own for rendering
SETTLE_STEP_M = 0.002
SETTLE_RUN = 3
MIN_FREE_RAM_GB = 20
MIN_FREE_GPU_MB = 4000
HERE = os.path.dirname(os.path.abspath(__file__))


def family_of(rel):
    suite = rel.split("/")[0]
    return lc.scene_family(rel) if suite in ("libero_90", "libero_10") else suite


def task_slug(rel):
    return lc.slug(os.path.basename(rel).replace("_demo.hdf5", ""))


def clip_id(rel, demo, camera):
    return f"libero_{rel.split('/')[0].replace('libero_', '')}_{task_slug(rel)}_{demo}_{camera}"


def find_file(rel):
    for base in (os.path.join(lc.DATA_ROOT, "hdf5"), os.path.join(lc.HOME, "sim_video/data/libero_inspect")):
        if os.path.exists(os.path.join(base, rel)):
            return os.path.join(base, rel)
    raise FileNotFoundError(rel)


# ----------------------------------------------------------------------------------------------- episode events
def settle_index(model, qpos):
    """(i0, ok): first state index from which every free object is at rest (no object moves more than SETTLE_STEP_M
    per state for SETTLE_RUN steps). Used for the events of the selection (episode times after settling)."""
    roots = simclip.free_object_roots(model)
    if not roots:
        return 0, True
    data = mujoco.MjData(model)
    n = min(len(qpos), SETTLE_MAX_STATES + SETTLE_RUN + 1)
    P = []
    for i in range(n):
        data.qpos[:] = qpos[i]
        mujoco.mj_kinematics(model, data)
        P.append(np.array([data.xpos[b] for b in roots]))
    step = np.linalg.norm(np.diff(np.array(P), axis=0), axis=2).max(axis=1)
    for i in range(min(SETTLE_MAX_STATES, len(step) - SETTLE_RUN) + 1):
        if (step[i:i + SETTLE_RUN] < SETTLE_STEP_M).all():
            return i, True
    return SETTLE_MAX_STATES, False


def episode_events(model, qpos, hz):
    """First time (s, from qpos[0]) a gripper body touches a non-robot, non-support body, and first time a free
    object moves > MOVE_M or a non-robot joint changes > JOINT_CHANGE. None if it never happens."""
    data = mujoco.MjData(model)
    names = [simclip.body_name(model, b) for b in range(model.nbody)]
    is_robot = np.array([n.startswith(ROBOT_START) for n in names])
    is_grip = np.array([n.startswith(GRIPPER_START) for n in names])
    is_support = np.array([b == 0 or any(w in names[b].lower() for w in SUPPORT_WORDS) for b in range(model.nbody)])
    roots = [b for b in simclip.free_object_roots(model) if not names[b].startswith(ROBOT_START)]
    arts = simclip.articulated_joints(model, ROBOT_START)
    first_contact = first_motion = contact_body = motion_what = None
    p0 = j0 = None
    for i in range(len(qpos)):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        if first_contact is None:
            for c in data.contact[:data.ncon]:
                if c.dist > CONTACT_DIST:
                    continue
                b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                for g, o in ((b1, b2), (b2, b1)):
                    if is_grip[g] and not is_robot[o] and not is_support[o]:
                        first_contact, contact_body = i / hz, names[o]
        p = np.array([data.xpos[b] for b in roots])
        j = np.array([data.qpos[model.jnt_qposadr[k]] for k, _ in arts])
        if i == 0:
            p0, j0 = p, j
        elif first_motion is None:
            dp = np.linalg.norm(p - p0, axis=1) if len(roots) else np.zeros(0)
            dj = np.abs(j - j0) if len(arts) else np.zeros(0)
            if (dp > MOVE_M).any():
                first_motion, motion_what = i / hz, names[roots[int(dp.argmax())]]
            elif (dj > JOINT_CHANGE).any():
                first_motion, motion_what = i / hz, arts[int(dj.argmax())][1]
        if first_contact is not None and first_motion is not None:
            break
    return {"first_contact_s": first_contact, "contact_body": contact_body,
            "first_motion_s": first_motion, "motion_of": motion_what}


# ----------------------------------------------------------------------------------------------- resources
def wait_for_memory(log=print):
    """Memory guard: wait while available RAM < MIN_FREE_RAM_GB or free GPU memory < MIN_FREE_GPU_MB."""
    while True:
        with open("/proc/meminfo") as fh:
            avail = {l.split(":")[0]: int(l.split()[1]) for l in fh}["MemAvailable"] / 2 ** 20
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout.split("\n")[0]
            tot, used = (float(v) for v in out.split(","))
            gpu_free = tot - used
        except Exception:  # no reading: do not block on the GPU
            gpu_free = float("inf")
        if avail >= MIN_FREE_RAM_GB and gpu_free >= MIN_FREE_GPU_MB:
            return
        log(f"memory guard: RAM available {avail:.1f} GB, GPU free {gpu_free:.0f} MB; waiting 60 s")
        time.sleep(60)


# ----------------------------------------------------------------------------------------------- one clip
def render_job(job, fam_cams, scene_texts, task_prompts):
    rel, demo, camera = job["file"], job["demo"], job["camera"]
    fam = family_of(rel)
    if fam not in fam_cams:
        raise KeyError(f"no camera settings for family {fam}")
    key = f"{fam}|{camera}"
    if key not in scene_texts:
        raise KeyError(f"no scene text for {key}")
    tp = task_prompts[rel]
    with h5py.File(find_file(rel), "r") as f:
        instr, hz, bddl = lc.task_info(f)
        g = f["data"][demo]
        xml = g.attrs["model_file"]
        states = g["states"][()]
    fc = fam_cams[fam]
    if "agentview_fovy" in fc:  # study families: narrower agentview (dark desk-mesh corners at 45 deg)
        xml = lcam.set_camera_fovy(xml, "agentview", fc["agentview_fovy"])
    model0 = simclip.load_model(xml, cameras={})
    qpos = states[:, 1:1 + model0.nq]
    i0, settled = settle_index(model0, qpos)
    base, zt, _ = lcam.scene_reference(model0, qpos[i0])
    tq = lcam.threequarter(base, zt, fc.get("side", -1), fc.get("fwd", lcam.FWD), fc.get("up", lcam.UP),
                           offset=fc.get("offset", lcam.OFFSET))
    ev = episode_events(model0, qpos[i0:], hz)
    t0 = i0 / hz  # events in episode time of the recorded states
    ev_ep = {k: (None if ev[k] is None else round(ev[k] + t0, 3)) for k in ("first_contact_s", "first_motion_s")}
    cid = clip_id(rel, demo, camera)
    out_dir = os.path.join(lc.TRAIN_ROOT, "libero", camera)
    # v2 defaults (gripper0_/robot0_right_hand grippers, robot0_/gripper0_/mount0_ robot, robosuite finger groups,
    # geom group 0 hidden, settled start) match LIBERO's Panda.
    summary = simclip.render_clip(xml, states, hz, camera, out_dir, cid, cameras={"threequarter": tq})
    start = summary["clip_start_s"]
    meta = json.load(open(os.path.join(out_dir, cid + ".json")))
    settle = meta["episode"].get("settle", {})
    t_show = max(t0, float(meta["episode"].get("settle_skip_s") or 0.0))
    cut_ok = start <= t_show + 1e-6 or all(ev_ep[k] is None or ev_ep[k] >= start + MARGIN_S - 1e-6
                                           for k in ("first_contact_s", "first_motion_s"))
    pad = summary["facts"]["pad_start_s"]
    action = tp["action_text_padded"] if pad > 0.5 else tp["action_text"]
    suite = rel.split("/")[0]
    extra = {"libero": {"suite": suite, "family": fam, "file": rel, "demo": demo,
                        "source_file": f"yifengzhu-hf/LIBERO-datasets/{rel}", "bddl": bddl,
                        "instruction_original": instr, "instruction_used": tp["instruction_used"],
                        "relation": tp.get("relation"), "control_hz": hz, "num_states": int(len(states)),
                        "our_settle_states": int(i0), "v2_settle": settle, "events_episode_s": ev_ep,
                        "events_detail": {"contact_body": ev["contact_body"], "motion_of": ev["motion_of"]},
                        "clean_cut_ok": bool(cut_ok), "threequarter_camera": tq,
                        "agentview_fovy": fc.get("agentview_fovy")},
             "instruction_original": instr}
    line = simclip.manifest_line_v2(
        lc.TRAIN_ROOT, f"libero/{camera}/{cid}.mp4", "libero", f"{suite}/{task_slug(rel)}",
        f"libero/{suite}/{task_slug(rel)}/{demo}", "train", camera, scene_texts[key], action, tp["claims"],
        "scene_text: libero agent after viewing test frames of the scene family; action_text: LIBERO language "
        "instruction (colour words checked against frames) in present tense; claims: BDDL goal",
        visual_review=None, extra=extra)
    if not cut_ok:
        raise ValueError(f"clean-cut rule: events {ev_ep} before clip start {start} + {MARGIN_S} s")
    return cid, line, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--log", default="render_v2")
    a = p.parse_args()
    jobs = json.load(open(a.jobs))[a.shard::a.nshards]
    fam_cams = json.load(open(os.path.join(HERE, "cameras_libero.json")))
    scene_texts = json.load(open(os.path.join(HERE, "scene_texts.json")))
    task_prompts = json.load(open(os.path.join(lc.DATA_ROOT, "task_prompts.json")))
    log_path = os.path.join(lc.DATA_ROOT, f"{a.log}_{a.shard}.jsonl")
    done = set()
    if os.path.exists(log_path):  # resume: skip jobs already logged as ok
        for l in open(log_path):
            r = json.loads(l)
            if r["ok"]:
                done.add((r["job"]["file"], r["job"]["demo"], r["job"]["camera"]))
    for k, job in enumerate(jobs):
        if (job["file"], job["demo"], job["camera"]) in done:
            continue
        if k % 10 == 0:
            wait_for_memory()
        t0 = time.time()
        rec = {"id": clip_id(job["file"], job["demo"], job["camera"]), "job": job, "ok": False, "error": None,
               "line": None}
        try:
            cid, line, summary = render_job(job, fam_cams, scene_texts, task_prompts)
            rec.update(ok=True, line=line)
        except Exception as e:  # record and continue (replacement demos are chosen afterwards)
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc()[-1500:]
            # keep the files of a failed clip for diagnosis, outside the dataset folder
            src = os.path.join(lc.TRAIN_ROOT, "libero", job["camera"])
            dst = os.path.join(lc.DATA_ROOT, "failed", job["camera"])
            for suf in (".mp4", ".json", "_first.png", "_sheet.png"):
                if os.path.exists(os.path.join(src, rec["id"] + suf)):
                    os.makedirs(dst, exist_ok=True)
                    os.replace(os.path.join(src, rec["id"] + suf), os.path.join(dst, rec["id"] + suf))
        rec["render_s"] = round(time.time() - t0, 2)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{k + 1}/{len(jobs)}] {rec['id']}: {'ok' if rec['ok'] else rec['error'][:200]} ({rec['render_s']} s)",
              flush=True)


if __name__ == "__main__":
    main()
