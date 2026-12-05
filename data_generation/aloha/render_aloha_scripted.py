"""Render 5-s clips of recorded ALOHA scripted episodes with simclip v2, 2 cameras per episode.

States: ACT's joint-space replay `qpos` (the episode ACT records), simulated with ACT's unmodified code under
MuJoCo 2.3.3 + dm_control 1.0.9 (record_act_mj233.py, isolated env ~/sim_video/third_party/aloha_env), 50 Hz.
Rendered with the joint-space ALOHA XML (no mocap bodies) in ~/sim_video/.venv (MuJoCo 3.17; kinematics only).
An episode is used only if ACT's success AND our end-state success hold for the replay (record_act_mj233.py) and the
window rule below holds (select_scripted.py marks these "use" / "spare").

Cameras (both are ACT's own scene cameras, same pose and targeting mode, only the vertical field of view changed):
    top    'top'   camera, fovy 63.84 deg instead of 78 deg
    angle  'angle' camera, fovy 63.84 deg instead of 78 deg
63.84 deg = 2 atan((480/624) tan(39 deg)): a 640x480 image at fovy 78, scaled to 832x624 and center-cropped to
832x480, is exactly a 832x480 image at fovy 63.84 deg. So the scripted 'top' clips have the same framing as the
human 'top' clips (convert_aloha_human.py), which are made by this scale-and-crop.

Window rule (times in episode seconds, 50 Hz states, last state at T = 7.98 s):
    t_grasp = first state where a right-arm finger touches the cube (transfer) or any finger touches peg or socket
              (insertion), from MuJoCo contacts of the recorded state
    t_key   = transfer: last state where a right-arm finger touches the cube (release after the handover);
              insertion: first state where the peg touches the pin (insertion done)
    end_s   = min(T, t_grasp + 4.5), start = end_s - 5
    keep the window only if t_grasp >= start + 0.5 and t_key <= end_s - 0.5 (both events inside, with 0.5 s margin)

Usage:
    MUJOCO_GL=egl nice -n 10 ~/sim_video/.venv/bin/python render_aloha_scripted.py --task transfer_cube --episodes 0
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simclip"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simclip  # noqa: E402  (version 2)
import aloha_sim as A  # noqa: E402

assert simclip.SCHEMA_VERSION == 2, simclip.__file__
ROOT = os.path.expanduser("~/sim_video/data/train_v1")
EPISODES = os.path.expanduser("~/sim_video/data/aloha/scripted_mj233")
CONTROL_HZ = 50.0
FOVY = float(np.degrees(2 * np.arctan((480 / 624) * np.tan(np.radians(39.0)))))  # 63.84
CAMERAS = ("top", "angle")
FINGERS = {arm: (f"vx300s_{arm}/left_finger_link", f"vx300s_{arm}/right_finger_link") for arm in ("left", "right")}
GRIPPER_PREFIXES = FINGERS["left"] + FINGERS["right"]  # exact body names (prefix match at the start of the name)
FINGER_GROUPS = tuple(tuple((f,) for f in FINGERS[arm]) for arm in ("left", "right"))  # 2 hands x 2 fingers
ROBOT_PREFIXES = ("vx300s_left", "vx300s_right")
STATES_NOTE = ("ACT joint-space replay qpos (record_sim_episodes procedure), simulated with ACT's unmodified code "
               "under MuJoCo 2.3.3 + dm_control 1.0.9 (record_act_mj233.py); rendered with the joint-space XML "
               "(no mocap bodies) in MuJoCo 3.17")


def render_xml(xml):
    """The recorded scene with the vertical field of view of the two cameras set to FOVY."""
    for cam in CAMERAS:
        old = f'<camera name="{cam}" pos='
        i = xml.index(old)
        j = xml.index("/>", i)
        tag = xml[i:j]
        assert 'fovy="78"' in tag, tag
        xml = xml[:i] + tag.replace('fovy="78"', f'fovy="{FOVY:.4f}"') + xml[j:]
    return xml


def contact_events(xml, qpos, task):
    """Per-state contact flags from the recorded joint positions (mj_forward runs collision detection)."""
    p = A.Physics(xml)
    m, d = p.model, p.data
    obj = ["red_box"] if task == "transfer_cube" else ["red_peg", "socket-1", "socket-2", "socket-3", "socket-4"]
    flags = {"right": [], "left": [], "pin": []}
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        pairs = p.contact_pairs()
        touch = lambda arm: any((a in obj and b.startswith(f"vx300s_{arm}/") and "finger" in b) or
                                (b in obj and a.startswith(f"vx300s_{arm}/") and "finger" in a) for a, b in pairs)
        flags["right"].append(touch("right"))
        flags["left"].append(touch("left"))
        flags["pin"].append(("red_peg", "pin") in pairs or ("pin", "red_peg") in pairs)
    return {k: np.array(v) for k, v in flags.items()}


def choose_window(flags, task, n):
    T = (n - 1) / CONTROL_HZ
    any_touch = flags["right"] | flags["left"]
    first = lambda f: float(np.argmax(f)) / CONTROL_HZ if f.any() else None
    last = lambda f: float(len(f) - 1 - np.argmax(f[::-1])) / CONTROL_HZ if f.any() else None
    if task == "transfer_cube":
        t_grasp, t_key = first(flags["right"]), last(flags["right"])
        events = {"t_right_first_touch": t_grasp, "t_left_first_touch": first(flags["left"]),
                  "t_right_last_touch": t_key}
    else:
        t_grasp, t_key = first(any_touch), first(flags["pin"])
        events = {"t_first_finger_touch": t_grasp, "t_right_first_touch": first(flags["right"]),
                  "t_left_first_touch": first(flags["left"]), "t_peg_pin_first_touch": t_key}
    if t_grasp is None or t_key is None:
        return None, events
    end = min(T, t_grasp + 4.5)
    start = end - (simclip.FRAMES - 1) / simclip.FPS
    ok = t_grasp >= start + 0.5 - 1e-9 and t_key <= end - 0.5 + 1e-9
    events.update({"window_start_s": round(start, 3), "window_end_s": round(end, 3), "window_ok": bool(ok)})
    return (round(end, 4) if ok else None), events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(A.TASKS), required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--cameras", nargs="+", default=list(CAMERAS))
    a = p.parse_args()
    for e in a.episodes:
        path = os.path.join(EPISODES, a.task, f"episode_{e:03d}.hdf5")
        ep = A.load_episode(path)
        if not (ep["success"] and ep["end_success"]):
            print(f"{a.task} {e}: skipped (replay did not succeed)", flush=True)
            continue
        qpos = ep["qpos"]
        xml = render_xml(ep["xml"])
        flags = contact_events(ep["xml"], qpos, a.task)
        end_s, events = choose_window(flags, a.task, len(qpos))
        if end_s is None:
            print(f"{a.task} {e}: skipped (window rule not met) {events}", flush=True)
            continue
        for cam in a.cameras:
            t0 = time.time()
            cid = f"aloha_{a.task}_scripted_{e:03d}_{cam}"
            out = os.path.join(ROOT, "aloha", cam)
            try:
                s = simclip.render_clip(xml, qpos, CONTROL_HZ, cam, out, cid, cameras={}, roots={}, hide_groups=(),
                                        gripper_prefixes=GRIPPER_PREFIXES, robot_prefixes=ROBOT_PREFIXES,
                                        finger_groups=FINGER_GROUPS, state_layout="qpos", end_s=end_s)
            except ValueError as err:
                print(f"{cid}: FAILED {err}", flush=True)
                continue
            jpath = os.path.join(out, cid + ".json")  # our episode information (read by make_manifest_aloha_v3.py)
            with open(jpath) as fh:
                meta = json.load(fh)
            meta["aloha"] = {"source": "aloha_scripted", "task": a.task, "episode": e, "seed": int(ep["seed"]),
                             "episode_file": path, "states": STATES_NOTE,
                             "mujoco_version_sim": str(ep.get("mujoco_version")),
                             "dm_control_version_sim": str(ep.get("dm_control_version")),
                             "camera": cam, "camera_fovy_deg": round(FOVY, 4), "events": events,
                             "window_rule": "end_s = min(T, t_grasp + 4.5); grasp and key event >= 0.5 s inside"}
            with open(jpath, "w") as fh:
                json.dump(meta, fh)
            f = s["facts"]
            o = {k: (v["moved_cm"], v["rise_cm"], v["grasp_s"], v["end_supports"]) for k, v in f["objects"].items()}
            print(f"{cid}: start {s['clip_start_s']} s, end {end_s} s, objects {o}, min contact "
                  f"{f['min_contact_dist_mm']} mm, penetration frames {len(f['penetration_frames'])} "
                  f"({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
