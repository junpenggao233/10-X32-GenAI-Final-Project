"""Shared renderer for simulator clips (MimicGen, LIBERO, ALOHA, ...) in one fixed video format. Version 2.

Every clip: H.264 .mp4, yuv420p, crf 18, 24 fps, 832 x 480, exactly 121 frames (5 s). Frame 0 is the image
Wan2.2-TI2V-5B is conditioned on. A clip always ENDS at end_s (default: the last recorded state). If the episode is
shorter than 5 s, the clip starts with the FIRST recorded state held still ("padding at the start"); we never freeze
the last state, because generated demos often end while objects still move.

Input per episode: the MuJoCo scene (MJCF XML string) and the recorded states at the control rate (Hz). No physics is
recomputed; joint positions are interpolated to the video rate (free/ball quaternions by slerp).

Outputs per clip (OUT/ID.*), written under temporary names and renamed only after the whole clip succeeded:
    ID.mp4        the clip
    ID_first.png  frame 0 DECODED from ID.mp4 (the exact image training is conditioned on)
    ID_sheet.png  8 evenly spaced frames, for writing and checking prompts
    ID.json       schema_version 2: state checks, camera (per frame if it moves), per-frame object positions, pixels,
                  depth and visibility, per-frame values of the non-robot joints, touching contacts per frame, and
                  FACTS (see compute_facts)

Changes from version 1 (audit reviews/astra_review_1_plan_code.md; details in CHANGES.md): contacts count only if
dist <= touch_tol_m (H3); gripper and robot bodies are matched by name PREFIX (H3); new facts grasp_s, touch_s,
start/end supports, start_object_contacts, rise_cm, positions, in_view_frac, joint ranges and move_s, penetration
(H2, H3, M3, M4, H5); state validation and mocap restore (H4); manifest schema v2 with claims (H1, H2, H7);
robosuite looked up only when its assets are used (M5); per-frame camera and depth (M6); decoded _first.png and atomic
outputs (L3).
"""
import hashlib
import importlib.util
import json
import os
import re

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

SCHEMA_VERSION = 2
FPS = 24.0
FRAMES = 121
WIDTH = 832
HEIGHT = 480

TOUCH_TOL_M = 0.001        # a contact counts as touching only if its signed distance dist <= this (m)
PENETRATION_TOL_M = 0.003  # a frame "penetrates" if some contact has dist < -this (m)
JOINT_SPEED_TOL = 0.01     # a non-robot joint "moves" while |d value / dt| > this (rad/s or m/s)
TIME_REL_TOL = 0.02        # recorded time steps must equal 1/control_hz within this relative error
SETTLE_SPEED_TOL = 0.02    # settled start: every in-view free object moves slower than this (m/s) ...
ROBOT_SPEED_TOL = 0.1      # ... and, if the clip is padded, no robot joint moves faster than this (rad/s or m/s)

# Body-name PREFIXES (matched at the start of the name, never as substrings). Defaults are for robosuite scenes
# (MimicGen, LIBERO); other sources must pass their own.
GRIPPER_PREFIXES = ("gripper0_", "robot0_right_hand")
ROBOT_PREFIXES = ("robot0_", "gripper0_", "mount0_")
# Finger groups for grasp detection: a tuple of hands, each a tuple of fingers, each a tuple of body-name prefixes.
# A grasp needs >= 1 touching body on EACH finger of one hand. robosuite Panda bodies: gripper0_leftfinger,
# gripper0_finger_joint1_tip (left finger); gripper0_rightfinger, gripper0_finger_joint2_tip (right finger).
# ALOHA example: ((("vx300s_left/left_finger_link",), ("vx300s_left/right_finger_link",)),
#                 (("vx300s_right/left_finger_link",), ("vx300s_right/right_finger_link",)))
FINGER_GROUPS = ((("gripper0_leftfinger", "gripper0_finger_joint1"), ("gripper0_rightfinger", "gripper0_finger_joint2")),)

# Asset folders. The recorded XML files contain absolute paths of the machine that recorded them; each entry maps
# "<anything>/<marker>/<next>" to "<local>/<next>", where <next> is the folder that must follow the marker
# (default "models/"; e.g. LIBERO's old package name "chiliocosm" is followed by "assets/"). The <next> condition
# keeps "mimicgen_envs/models/robosuite/assets/..." from matching the robosuite rule. A value None means: the
# installed Python package of that name (looked up only if the XML uses that marker). Agents may add entries:
# ASSET_ROOTS["chiliocosm"] = ("/path/to/libero/libero", "assets/").
HOME = os.path.expanduser("~")
ASSET_ROOTS = {
    "robosuite": None,  # the installed package, looked up only when the XML uses robosuite assets
    "mimicgen_envs": f"{HOME}/sim_video/third_party/mimicgen-main/mimicgen",
    "robosuite_task_zoo": f"{HOME}/sim_video/third_party/robosuite-task-zoo-main/robosuite_task_zoo",
}

# Our own cameras for robosuite table scenes (table top z = 0.80 m, robot base at x = -0.56 m).
CUSTOM_CAMERAS = {
    "threequarter": dict(eye=(0.75, -0.75, 1.48), target=(-0.2, 0.0, 1.05), fovy=45.0),
}


# ----------------------------------------------------------------------------------------------- scene loading
def _marker_pattern(marker, nxt):
    return r'file="[^"]*/' + re.escape(marker) + r'/(?=' + re.escape(nxt) + r')'


def fix_asset_paths(xml, roots=None):
    roots = dict(ASSET_ROOTS if roots is None else roots)
    for marker in list(roots):
        local = roots[marker]
        nxt = local[1] if isinstance(local, tuple) else "models/"
        path = local[0] if isinstance(local, tuple) else local
        if path is None:
            if not re.search(_marker_pattern(marker, nxt), xml):
                del roots[marker]  # not used by this XML: do not require the package (audit M5)
                continue
            spec = importlib.util.find_spec(marker)
            if spec is None or not spec.submodule_search_locations:
                raise FileNotFoundError(f"the XML uses '{marker}/{nxt}' assets but the package '{marker}' is not "
                                        f"installed; pass roots={{'{marker}': '/path/to/{marker}'}}")
            roots[marker] = (spec.submodule_search_locations[0], nxt)
    for marker, local in roots.items():
        local, nxt = local if isinstance(local, tuple) else (local, "models/")
        xml = re.sub(_marker_pattern(marker, nxt), f'file="{local}/', xml)
    missing = [p for p in re.findall(r'file="([^"]+)"', xml) if not os.path.exists(os.path.normpath(p))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} asset files not found after path fixing, e.g. {missing[0]}")
    return xml


def add_lookat_camera(xml, name, eye, target, fovy=45.0):
    """Insert a fixed camera at `eye` looking at `target` (MuJoCo cameras look along their -z axis, y up)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = target - eye
    if np.linalg.norm(d) < 1e-9:
        raise ValueError(f"camera {name}: eye and target coincide")
    if not 0.0 < float(fovy) < 180.0:
        raise ValueError(f"camera {name}: fovy={fovy} must be in (0, 180) degrees")
    forward = d / np.linalg.norm(d)
    world_up = [0.0, 0.0, 1.0] if abs(forward[2]) < 0.999 else [0.0, 1.0, 0.0]  # vertical view: use +y as up
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    axes = " ".join(f"{v:.6f}" for v in np.concatenate([right, up]))
    pos = " ".join(f"{v:.4f}" for v in eye)
    tag = f'<camera name="{name}" pos="{pos}" xyaxes="{axes}" fovy="{fovy}"/>'
    if re.search(r"<worldbody\s*/>", xml):
        return re.sub(r"<worldbody\s*/>", lambda m: "<worldbody>" + tag + "</worldbody>", xml, count=1)
    return re.sub(r"(<worldbody[^>]*>)", lambda m: m.group(1) + tag, xml, count=1)


def load_model(xml, cameras=None, roots=None, width=WIDTH, height=HEIGHT):
    """MjModel from a recorded XML, with asset paths fixed and our cameras added (default: CUSTOM_CAMERAS)."""
    for name, cam in (CUSTOM_CAMERAS if cameras is None else cameras).items():
        xml = add_lookat_camera(xml, name, cam["eye"], cam["target"], cam.get("fovy", 45.0))
    model = mujoco.MjModel.from_xml_string(fix_asset_paths(xml, roots))
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    return model


def scene_option(hide_groups=(0,)):
    """Hide geom groups (robosuite puts collision shapes in group 0 and visual meshes in group 1)."""
    opt = mujoco.MjvOption()
    for g in hide_groups:
        opt.geomgroup[g] = 0
    return opt


# ----------------------------------------------------------------------------------------------- state validation
def quaternion_slices(model):
    out = []
    for j in range(model.njnt):
        adr = model.jnt_qposadr[j]
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            out.append(slice(adr + 3, adr + 7))
        elif int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_BALL):
            out.append(slice(adr, adr + 4))
    return out


def validate_states(model, states, control_hz, state_layout="time_qpos_qvel", allow_irregular_time=False,
                    time_rel_tol=TIME_REL_TOL, mocap_pos=None, mocap_quat=None):
    """Check the recorded states against the model (audit H4). Returns (qpos, times, mocap, checks):
    times is None for a uniform clock (index / control_hz) or the recorded times (s, first = 0) when
    allow_irregular_time=True and the clock is irregular; mocap is None or (pos (T, nmocap, 3), quat (T, nmocap, 4));
    checks is the record stored in ID.json as state_checks. Raises ValueError on any failed check."""
    states = np.asarray(states, dtype=float)
    checks = {"layout": state_layout, "nq": int(model.nq), "nv": int(model.nv), "nmocap": int(model.nmocap)}
    if states.ndim != 2 or states.shape[0] < 2:
        raise ValueError(f"states must be a 2-D array with at least 2 rows, got shape {states.shape}")
    if not (np.isfinite(control_hz) and control_hz > 0):
        raise ValueError(f"control_hz={control_hz} must be a positive number")
    if not np.all(np.isfinite(states)):
        raise ValueError("states contain NaN or inf")
    checks.update(num_states=int(states.shape[0]), width=int(states.shape[1]), finite=True)
    times = None
    if state_layout == "time_qpos_qvel":
        want = 1 + model.nq + model.nv
        checks["width_expected"] = int(want)
        if states.shape[1] != want:
            raise ValueError(f"state width {states.shape[1]} != 1 + nq + nv = {want} (layout time_qpos_qvel)")
        qpos = states[:, 1:1 + model.nq]
        t = states[:, 0]
        if np.all(t == t[0]):
            checks["time"] = "constant time column: not used, uniform clock index / control_hz"
        else:
            dt = np.diff(t)
            dev = float(np.max(np.abs(dt * control_hz - 1.0)))
            checks["time_max_rel_dev"] = dev
            if dev <= time_rel_tol:
                checks["time"] = f"uniform: recorded steps equal 1/control_hz within {time_rel_tol:.0%}"
            elif allow_irregular_time:
                if np.any(dt <= 0):
                    raise ValueError("recorded times are not strictly increasing")
                times = t - t[0]
                checks["time"] = "irregular: interpolated on the recorded times"
            else:
                raise ValueError(f"recorded time steps differ from 1/control_hz = {1 / control_hz:.6f} s by up to "
                                 f"{dev:.1%} (> {time_rel_tol:.0%}); pass allow_irregular_time=True to interpolate "
                                 f"on the recorded times")
    elif state_layout == "qpos":
        checks["width_expected"] = int(model.nq)
        if states.shape[1] != model.nq:
            raise ValueError(f"state width {states.shape[1]} != nq = {model.nq} (layout qpos)")
        qpos = states
        checks["time"] = "not recorded: uniform clock index / control_hz"
    else:
        raise ValueError(f"unknown state_layout {state_layout!r}")
    qn = [np.linalg.norm(qpos[:, s], axis=1) for s in quaternion_slices(model)]
    if qn:
        lo = float(min(n.min() for n in qn))
        checks["quaternion_norm_min_max"] = [lo, float(max(n.max() for n in qn))]
        if lo < 1e-6:
            raise ValueError("a free/ball joint quaternion has zero norm")
    mocap = None
    if model.nmocap > 0:
        if mocap_pos is None or mocap_quat is None:
            raise ValueError(f"the model has {model.nmocap} mocap bodies; pass mocap_pos (T, nmocap, 3) and "
                             f"mocap_quat (T, nmocap, 4), or their geometry stays at the default pose")
        mp, mq = np.asarray(mocap_pos, float), np.asarray(mocap_quat, float)
        if mp.shape != (len(qpos), model.nmocap, 3) or mq.shape != (len(qpos), model.nmocap, 4):
            raise ValueError(f"mocap shapes {mp.shape}, {mq.shape} != ({len(qpos)}, {model.nmocap}, 3 / 4)")
        if not (np.all(np.isfinite(mp)) and np.all(np.isfinite(mq))) or np.linalg.norm(mq, axis=2).min() < 1e-6:
            raise ValueError("mocap arrays contain NaN/inf or zero quaternions")
        mocap = (mp, mq)
        checks["mocap"] = "restored from mocap_pos / mocap_quat"
    elif mocap_pos is not None or mocap_quat is not None:
        raise ValueError("mocap arrays given but the model has no mocap bodies")
    else:
        checks["mocap"] = "model has no mocap bodies"
    return qpos, times, mocap, checks


# ----------------------------------------------------------------------------------------------- time handling
def clip_window(num_states, control_hz, fps=FPS, frames=FRAMES, end_s=None, duration=None):
    """(start, end) in episode seconds of a clip that ends at `end_s` (default: the last recorded state).
    A negative start means padding with the first state. 0 <= end_s <= episode length. `duration` overrides
    (num_states - 1) / control_hz (used for recorded irregular times)."""
    if duration is None:
        duration = (num_states - 1) / control_hz
    end = duration if end_s is None else float(end_s)
    if end > duration + 1e-9:
        raise ValueError(f"end_s={end} is after the last recorded state ({duration} s); we never freeze the end")
    if end < 0:
        raise ValueError(f"end_s={end} is negative")
    return end - (frames - 1) / fps, end


def slerp(q0, q1, a):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def bracket(t, n, control_hz, times=None):
    """(i, a, kind): the state at time t lies between recorded states i and i+1 with fraction a in [0, 1);
    kind is 'pad' (before the first state), 'end' (at or after the last), or 'inside'."""
    if times is None:
        x = t * control_hz
        if x <= 0:
            return 0, 0.0, ("pad" if x < 0 else "inside")
        i = int(np.floor(x))
        if i >= n - 1:
            return n - 1, 0.0, "end"
        return i, x - i, "inside"
    if t <= times[0]:
        return 0, 0.0, ("pad" if t < times[0] else "inside")
    if t >= times[-1]:
        return n - 1, 0.0, "end"
    i = int(np.searchsorted(times, t, side="right") - 1)
    return i, float((t - times[i]) / (times[i + 1] - times[i])), "inside"


def qpos_at(qpos, t, control_hz, quats, times=None):
    """Joint positions at episode time t (s); t < 0 holds the first state, t past the end holds the last state."""
    i, a, kind = bracket(t, len(qpos), control_hz, times)
    if kind == "pad" or (kind == "inside" and i == 0 and a == 0.0):  # at or before the first state (as in v1)
        return qpos[0].copy()
    if kind == "end":
        return qpos[-1].copy()
    q = (1 - a) * qpos[i] + a * qpos[i + 1]
    for s in quats:
        q[s] = slerp(qpos[i][s], qpos[i + 1][s], a)
    return q


def mocap_at(mocap, t, control_hz, times=None):
    mp, mq = mocap
    i, a, kind = bracket(t, len(mp), control_hz, times)
    if kind != "inside" or a == 0.0:
        return mp[i].copy(), mq[i].copy()
    pos = (1 - a) * mp[i] + a * mp[i + 1]
    quat = np.array([slerp(mq[i][b], mq[i + 1][b], a) for b in range(mq.shape[1])])
    return pos, quat


# ----------------------------------------------------------------------------------------------- scene structure
def body_name(model, b):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"


def free_object_roots(model):
    """Body ids of the bodies attached to a free joint (the movable objects)."""
    return [int(model.jnt_bodyid[j]) for j in range(model.njnt)
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]


def object_root_of_body(model, roots):
    """Map every body id to the free-object root it belongs to (or -1)."""
    rootset = set(roots)
    out = np.full(model.nbody, -1, dtype=int)
    for b in range(model.nbody):
        c = b
        while c > 0 and c not in rootset:
            c = int(model.body_parentid[c])
        out[b] = c if c in rootset else -1
    return out


def is_gripper_body(name, prefixes):
    """True if the body name STARTS with one of the prefixes (v1 matched substrings: 'hand' matched
    'drawer_handle' and 'coffee_machine_cupppp_cup_handle_root')."""
    return any(name.startswith(p) for p in prefixes)


def articulated_joints(model, robot_prefixes):
    """Hinge/slide joints that do not belong to the robot (drawers, lids, doors, knobs)."""
    out = []
    movable = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in movable:  # int(): `enum in (...)` comparisons are unreliable
            continue
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        bn = body_name(model, int(model.jnt_bodyid[j]))
        if any(jn.startswith(p) or bn.startswith(p) for p in robot_prefixes):
            continue
        out.append((j, jn or f"joint{j}"))
    return out


def scene_index(model, gripper_prefixes=GRIPPER_PREFIXES, robot_prefixes=ROBOT_PREFIXES):
    """Names and classes of the bodies. label[b] is how body b appears in supports/pairs: its free-object root name
    if it belongs to a free object, else its own body name. Free roots that are robot/gripper bodies are not
    objects."""
    names = [body_name(model, b) for b in range(model.nbody)]
    robotish = tuple(gripper_prefixes) + tuple(robot_prefixes)
    roots = [b for b in free_object_roots(model) if not names[b].startswith(robotish)]
    root_of = object_root_of_body(model, roots)
    label = [names[root_of[b]] if root_of[b] >= 0 else names[b] for b in range(model.nbody)]
    grip = np.array([is_gripper_body(n, gripper_prefixes) for n in names], dtype=bool)
    return {"names": names, "roots": roots, "root_of": root_of, "label": label, "grip": grip,
            "arts": articulated_joints(model, robot_prefixes)}


def is_grasp(touched, finger_groups=FINGER_GROUPS):
    """True if the touching gripper bodies include >= 1 body on EACH finger of some hand (finger_groups None: >= 2
    distinct gripper bodies, the rule without finger information)."""
    if finger_groups is None:
        return len(touched) >= 2
    return any(all(any(b.startswith(tuple(f)) for b in touched) for f in hand) for hand in finger_groups)


def check_finger_groups(names, grip, finger_groups):
    """Every finger group must match at least one gripper body of the model (catches wrong prefixes)."""
    if finger_groups is None:
        return
    for hand in finger_groups:
        for f in hand:
            if not any(grip[b] and n.startswith(tuple(f)) for b, n in enumerate(names)):
                raise ValueError(f"finger group {f} matches no gripper body (gripper bodies: "
                                 f"{[n for b, n in enumerate(names) if grip[b]]})")


def robot_joints(model, robot_prefixes=ROBOT_PREFIXES, gripper_prefixes=GRIPPER_PREFIXES):
    """(joint id, name) of the hinge/slide joints that belong to the robot."""
    pre = tuple(robot_prefixes) + tuple(gripper_prefixes)
    movable = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    out = []
    for j in range(model.njnt):
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        if int(model.jnt_type[j]) in movable and (jn.startswith(pre) or
                                                   body_name(model, int(model.jnt_bodyid[j])).startswith(pre)):
            out.append((j, jn))
    return out


def find_settled_start(model, qpos, control_hz, idx, cam_id, width=WIDTH, height=HEIGHT, times=None, mocap=None,
                       touch_tol_m=TOUCH_TOL_M, speed_tol=SETTLE_SPEED_TOL, robot_prefixes=ROBOT_PREFIXES,
                       gripper_prefixes=GRIPPER_PREFIXES):
    """First recorded index s at which every free object whose center is in view rests: it touches some non-robot
    body (dist <= touch_tol_m; tables, other objects, fixed parts) and its center moves slower than speed_tol (m/s,
    forward difference of the recorded free-joint positions). Returns (s or None, info). info also holds the fastest
    robot joint at s (forward difference, rad/s or m/s)."""
    data = mujoco.MjData(model)
    robotish = tuple(robot_prefixes) + tuple(gripper_prefixes)
    adr = {b: int(model.jnt_qposadr[j]) for j in range(model.njnt)
           if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for b in [int(model.jnt_bodyid[j])]
           if b in idx["roots"]}
    t = np.arange(len(qpos)) / control_hz if times is None else np.asarray(times)
    n = len(qpos)
    why = None
    for i in range(n):
        j = i + 1 if i + 1 < n else i - 1
        data.qpos[:] = qpos[i]
        if mocap is not None:
            data.mocap_pos[:], data.mocap_quat[:] = mocap[0][i], mocap[1][i]
        mujoco.mj_forward(model, data)
        cam = camera_model(model, data, cam_id, width, height)
        fc = frame_contacts(model, data, idx, touch_tol_m)
        why = None
        for b in idx["roots"]:
            u, v, depth = project_depth(data.xpos[b], cam)
            if not (depth > 0 and 0 <= u < width and 0 <= v < height):
                continue  # parked or hidden objects do not count
            name = idx["names"][b]
            if not [s for s in fc["supports"].get(b, ()) if not s.startswith(robotish)]:
                why = f"{name} touches no non-robot body"
                break
            speed = float(np.linalg.norm(qpos[j, adr[b]:adr[b] + 3] - qpos[i, adr[b]:adr[b] + 3]) / abs(t[j] - t[i]))
            if speed >= speed_tol:
                why = f"{name} moves at {speed * 100:.1f} cm/s"
                break
        if why is None:
            j = i + 1 if i + 1 < n else i - 1
            speeds = [(abs(qpos[j, model.jnt_qposadr[k]] - qpos[i, model.jnt_qposadr[k]]) / abs(t[j] - t[i]), jn)
                      for k, jn in robot_joints(model, robot_prefixes, gripper_prefixes)]
            fast = max(speeds) if speeds else (0.0, None)
            return i, {"index": i, "time_s": round(float(t[i] - t[0]), 6),
                       "robot_joint_speed_max": round(float(fast[0]), 4), "robot_joint_fastest": fast[1]}
    return None, {"index": None, "last_reason": why}


def frame_contacts(model, data, idx, touch_tol_m=TOUCH_TOL_M, penetration_tol_m=PENETRATION_TOL_M):
    """Classify data.contact after mj_forward. Only contacts with dist <= touch_tol_m count as touching; the other
    entries are collision candidates inside the geom margin and are ignored (audit H3). Returns
      touch[root]    set of gripper body names touching free object `root` (body id)
      supports[root] set of names of all bodies touching the object: each touching body by its own body name and, if
                     it belongs to another free object, also by that object's root name
      pairs          set of sorted (root name, root name) of touching free-object pairs
      touching       {(body name, body name): smallest dist (m)} of all touching body pairs
      penetrating    {(body name, body name): smallest dist (m)} of the pairs with dist < -penetration_tol_m
      min_dist       smallest dist of all contacts (m, negative = penetration) or None; min_pair its body names"""
    names, root_of, label, grip = idx["names"], idx["root_of"], idx["label"], idx["grip"]
    out = {"touch": {}, "supports": {}, "pairs": set(), "touching": {}, "penetrating": {}, "min_dist": None,
           "min_pair": None}
    n = data.ncon
    if n == 0:
        return out
    dist = np.array(data.contact.dist[:n], dtype=float)
    g1 = np.array(data.contact.geom1[:n], dtype=int)
    g2 = np.array(data.contact.geom2[:n], dtype=int)
    for d, ga, gb in zip(dist, g1, g2):
        if ga < 0 or gb < 0:  # flex contacts have no geom pair
            continue
        b1, b2 = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
        key = tuple(sorted((names[b1], names[b2])))
        if out["min_dist"] is None or d < out["min_dist"]:
            out["min_dist"], out["min_pair"] = float(d), key
        if d < -penetration_tol_m:
            out["penetrating"][key] = min(float(d), out["penetrating"].get(key, np.inf))
        if d > touch_tol_m:
            continue
        out["touching"][key] = min(float(d), out["touching"].get(key, np.inf))
        r1, r2 = int(root_of[b1]), int(root_of[b2])
        for ra, bb, rb in ((r1, b2, r2), (r2, b1, r1)):
            if ra >= 0 and rb != ra:
                out["supports"].setdefault(ra, set()).update({names[bb], label[bb]})
                if grip[bb]:
                    out["touch"].setdefault(ra, set()).add(names[bb])
        if r1 >= 0 and r2 >= 0 and r1 != r2:
            out["pairs"].add(tuple(sorted((label[b1], label[b2]))))
    return out


# ----------------------------------------------------------------------------------------------- camera geometry
def check_camera_supported(model, cam_id):
    """Pixel metadata assumes a centred perspective camera defined by fovy (audit M6)."""
    proj = getattr(model, "cam_projection", None)
    if proj is not None and int(proj[cam_id]) != 0:
        raise ValueError("orthographic cameras are not supported for pixel metadata")
    if np.any(np.asarray(model.cam_sensorsize[cam_id]) != 0):
        raise ValueError("cameras with sensorsize/focal intrinsics are not supported for pixel metadata")


def camera_model(model, data, cam_id, width, height):
    fovy = float(model.cam_fovy[cam_id])
    f = 0.5 * height / np.tan(np.radians(fovy) / 2)
    return {"fovy_deg": fovy, "fx": f, "fy": f, "cx": width / 2, "cy": height / 2,
            "position": data.cam_xpos[cam_id].tolist(),
            "rotation_world_from_camera": data.cam_xmat[cam_id].reshape(3, 3).tolist()}


def project_depth(p, cam):
    """(u, v, depth): pixel coordinates and depth along the viewing direction (m; <= 0 means behind the camera)."""
    R = np.array(cam["rotation_world_from_camera"])
    x, y, z = R.T @ (np.asarray(p) - np.array(cam["position"]))
    depth = -z
    if depth <= 1e-9:
        return float("nan"), float("nan"), float(depth)
    return cam["cx"] + cam["fx"] * x / depth, cam["cy"] - cam["fy"] * y / depth, float(depth)


def project(p, cam):
    u, v, _ = project_depth(p, cam)
    return [u, v]


# ----------------------------------------------------------------------------------------------- facts
def intervals(flags, dt):
    """[[t_start, t_end], ...] (s, clip clock) of the runs where flags is True (one-frame runs give t_start = t_end)."""
    out, start = [], None
    for k, f in enumerate(flags):
        if f and start is None:
            start = k
        if not f and start is not None:
            out.append([round(start * dt, 3), round((k - 1) * dt, 3)])
            start = None
    if start is not None:
        out.append([round(start * dt, 3), round((len(flags) - 1) * dt, 3)])
    return out


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def compute_facts(track, dt, pad_start_s, settings=None):
    """Facts measured in the clip, used to write and to check prompts. All times in clip seconds (0 .. 5); positions
    are body origins (MuJoCo xpos) in world coordinates.

    pad_start_s: seconds at the clip start that hold the padding state; settle_skip_s: episode time of the settled
    start state (earlier, unsettled states are never shown; see render_clip)
    objects[name] (free objects, by root body name):
        moved_cm        max distance of the center from its frame-0 position
        lift_cm         max rise of the center above its frame-0 height
        rise_cm         max rise of the center above an EARLIER low point (catches lower-then-raise)
        net_dz_cm       end minus start height
        touch_s         intervals where >= 1 gripper body touches the object (dist <= touch tolerance)
        gripper_contact_s  same as touch_s (v1 name)
        grasp_s         intervals where >= 1 body of EACH finger of one hand touches the object (finger_groups;
                        without finger groups: >= 2 distinct gripper bodies)
        start_supports, end_supports   all bodies touching the object in the first / last frame, each by its own
                        body name (table, peg, drawer link, lid, gripper finger, ...) and, if it belongs to another
                        free object, also by that object's root name
        start_pos_m, end_pos_m, speed_end_cm_s (last two frames), in_view_frac (fraction of frames whose center
                        projects inside the image in front of the camera; no occlusion test)
    start_object_contacts, end_object_contacts: free-object pairs touching in the first / last frame
    start_support_pos_m, end_support_pos_m: position of every body named in some start / end supports that is not a
        free-object root (free objects: objects[name].start_pos_m / end_pos_m)
    articulations[joint] (non-robot hinge/slide): type, body, root, start, end, change, min, max (rad or m),
        range [lo, hi] if limited else null, move_s (intervals where |d value / dt| > joint_speed_tol)
    min_contact_dist_mm: smallest contact dist over all frames and all pairs (negative = penetration depth);
    deepest_contact {frame, bodies, dist_mm};
    penetrations: [frame, body1, body2, dist_mm, object1, object2] for every body pair with dist < -penetration_tol
        (object = free-object root name of the body or null);
    penetration_frames: frames with some penetration that does not involve an object with in_view_frac == 0
    """
    s = dict(touch_tol_m=TOUCH_TOL_M, penetration_tol_m=PENETRATION_TOL_M, joint_speed_tol=JOINT_SPEED_TOL,
             finger_groups=FINGER_GROUPS, settle_skip_s=0.0)
    s.update(settings or {})
    nfr = len(track["min_dist"])
    facts = {"pad_start_s": round(pad_start_s, 3), "settle_skip_s": round(float(s["settle_skip_s"]), 3),
             "last_frame_s": round((nfr - 1) * dt, 3),
             "touch_tol_mm": round(s["touch_tol_m"] * 1000, 3),
             "penetration_tol_mm": round(s["penetration_tol_m"] * 1000, 3),
             "joint_speed_tol": s["joint_speed_tol"], "gripper_bodies": sorted(track["gripper_bodies"]),
             "objects": {}, "start_object_contacts": [list(p) for p in sorted(track["pairs"][0])],
             "end_object_contacts": [list(p) for p in sorted(track["pairs"][-1])],
             "start_support_pos_m": {k: _r(v) for k, v in sorted(track["support_pos"][0].items())},
             "end_support_pos_m": {k: _r(v) for k, v in sorted(track["support_pos"][-1].items())},
             "articulations": {}}
    for name, pos in track["pos"].items():
        p = np.asarray(pos)
        disp = np.linalg.norm(p - p[0], axis=1)
        z = p[:, 2]
        touch = [len(b) >= 1 for b in track["touch"][name]]
        grasp = [is_grasp(b, s["finger_groups"]) for b in track["touch"][name]]
        facts["objects"][name] = {
            "moved_cm": round(float(disp.max()) * 100, 2),
            "lift_cm": round(float((z - z[0]).max()) * 100, 2),
            "rise_cm": round(float((z - np.minimum.accumulate(z)).max()) * 100, 2),
            "net_dz_cm": round(float(z[-1] - z[0]) * 100, 2),
            "gripper_contact_s": intervals(touch, dt),
            "touch_s": intervals(touch, dt),
            "grasp_s": intervals(grasp, dt),
            "start_supports": sorted(track["supports"][0].get(name, ())),
            "end_supports": sorted(track["supports"][-1].get(name, ())),
            "start_pos_m": _r(p[0]), "end_pos_m": _r(p[-1]),
            "speed_end_cm_s": round(float(np.linalg.norm(p[-1] - p[-2]) / dt) * 100, 2),
            "in_view_frac": round(float(np.mean(track["in_view"][name])), 3),
        }
    for name, vals in track["art"].items():
        v = np.asarray(vals)
        info = track["art_info"][name]
        seg = np.abs(np.diff(v)) / dt > s["joint_speed_tol"]
        moving = np.zeros(len(v), bool)
        moving[:-1] |= seg
        moving[1:] |= seg
        facts["articulations"][name] = {
            "type": info["type"], "body": info["body"], "root": info["root"],
            "start": round(float(v[0]), 4), "end": round(float(v[-1]), 4), "change": round(float(v[-1] - v[0]), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4), "range": info["range"],
            "move_s": intervals(moving.tolist(), dt)}
    md = [d for d in track["min_dist"] if d is not None]
    if md:
        k = int(np.argmin([np.inf if d is None else d for d in track["min_dist"]]))
        facts["min_contact_dist_mm"] = round(float(track["min_dist"][k]) * 1000, 3)
        facts["deepest_contact"] = {"frame": k, "bodies": list(track["min_pair"][k]),
                                    "dist_mm": facts["min_contact_dist_mm"]}
    else:
        facts["min_contact_dist_mm"], facts["deepest_contact"] = None, None
    obj_of = track["object_of_body"]
    pens = [[k, b1, b2, round(d * 1000, 3), obj_of.get(b1), obj_of.get(b2)]
            for k, frame in enumerate(track["penetrating"]) for (b1, b2), d in sorted(frame.items())]
    facts["penetrations"] = pens
    facts["penetration_frames"] = penetration_frames(pens, facts["objects"])
    return facts


def penetration_frames(penetrations, objects):
    """Frames with a penetration that does not involve an object never in view (parked objects, audit M4)."""
    hidden = {n for n, o in objects.items() if o["in_view_frac"] <= 0}
    return sorted({p[0] for p in penetrations if p[4] not in hidden and p[5] not in hidden})


# ----------------------------------------------------------------------------------------------- rendering
def contact_sheet(frames, path, n=8, cols=4, fps=FPS):
    """frames: list of all frames, or {frame index: image} holding (at least) the n evenly spaced frames."""
    total = (max(frames) + 1) if isinstance(frames, dict) else len(frames)
    idx = np.linspace(0, total - 1, n).round().astype(int)
    cells = []
    for k in idx:
        im = Image.fromarray(frames[int(k)]).resize((416, 240))
        ImageDraw.Draw(im).text((8, 8), f"frame {k}  t={k / fps:.2f}s", fill=(255, 255, 0))
        cells.append(np.asarray(im))
    rows = [np.concatenate(cells[i:i + cols], 1) for i in range(0, n, cols)]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def render_clip(xml, states, control_hz, camera, out_dir, clip_id, cameras=None, roots=None, hide_groups=(0,),
                gripper_prefixes=GRIPPER_PREFIXES, robot_prefixes=ROBOT_PREFIXES, state_layout="time_qpos_qvel",
                fps=FPS, frames=FRAMES, width=WIDTH, height=HEIGHT, end_s=None, touch_tol_m=TOUCH_TOL_M,
                penetration_tol_m=PENETRATION_TOL_M, joint_speed_tol=JOINT_SPEED_TOL, mocap_pos=None,
                mocap_quat=None, allow_irregular_time=False, time_rel_tol=TIME_REL_TOL, finger_groups=FINGER_GROUPS,
                settle_start=True, settle_speed_tol=SETTLE_SPEED_TOL, robot_speed_tol=ROBOT_SPEED_TOL):
    """Render one clip that ends at `end_s` (episode seconds; default the last recorded state). Returns a summary
    dict {id, mp4, json, facts, clip_start_s, state_checks}; everything is also stored in ID.json.

    Settled start (settle_start=True, default): the episode is taken to start at the first recorded state s where
    every in-view free object touches a non-robot body and moves slower than settle_speed_tol (find_settled_start;
    e.g. MimicGen Stack places the cubes 1 cm above the table in its first state). Earlier states are never shown;
    a clip that needs padding is padded with state s. If padding is needed and some robot joint moves faster than
    robot_speed_tol at s, or no settled state exists, ValueError is raised (padding would freeze a moving arm or
    floating objects): skip the demo or pass an end_s that needs no padding. settle_start=False: v1 behaviour.
    finger_groups: hands -> fingers -> body-name prefixes for grasp_s (see FINGER_GROUPS); None: >= 2 bodies.

    states: array (T, ...) in `state_layout`: "time_qpos_qvel" (robosuite flattened MjSimState; width must be exactly
        1 + nq + nv) or "qpos" (width nq).
    cameras: our extra look-at cameras to insert (default CUSTOM_CAMERAS, made for robosuite table scenes;
        pass {} for other scenes and use their own cameras or your own dict).
    gripper_prefixes / robot_prefixes: body-name prefixes (matched at the start of the name) of the gripper bodies
        and of all robot bodies; defaults are robosuite's. Other sources must pass their own.
    mocap_pos (T, nmocap, 3), mocap_quat (T, nmocap, 4): required if the model has mocap bodies.
    allow_irregular_time: interpolate on the recorded times when they are not uniform at control_hz.
    """
    model = load_model(xml, cameras, roots, width, height)
    data = mujoco.MjData(model)
    qpos, times, mocap, checks = validate_states(model, states, control_hz, state_layout, allow_irregular_time,
                                                 time_rel_tol, mocap_pos, mocap_quat)
    quats = quaternion_slices(model)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        raise ValueError(f"camera {camera} not in scene")
    check_camera_supported(model, cam_id)
    idx = scene_index(model, gripper_prefixes, robot_prefixes)
    names, roots_ids = idx["names"], idx["roots"]
    obj = {b: names[b] for b in roots_ids}
    arts = idx["arts"]
    art_info = {}
    for j, n in arts:
        b = int(model.jnt_bodyid[j])
        art_info[n] = {"type": "hinge" if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide",
                       "body": names[b], "root": names[idx["root_of"][b]] if idx["root_of"][b] >= 0 else None,
                       "range": _r(model.jnt_range[j], 6) if int(model.jnt_limited[j]) else None}

    check_finger_groups(names, idx["grip"], finger_groups)

    duration = (len(qpos) - 1) / control_hz if times is None else float(times[-1])
    start, end = clip_window(len(qpos), control_hz, fps, frames, end_s, duration)
    settle = {"enabled": bool(settle_start), "padding_state": 0}
    t_pad = 0.0  # episode time of the state used for padding (and the first state that can be shown)
    if settle_start:
        s, info = find_settled_start(model, qpos, control_hz, idx, cam_id, width, height, times, mocap, touch_tol_m,
                                     settle_speed_tol, robot_prefixes, gripper_prefixes)
        settle.update(info)
        if s is None:
            if start < 0:
                raise ValueError(f"{clip_id}: no recorded state where all in-view objects rest (last reason: "
                                 f"{info['last_reason']}); the clip needs {-start:.2f} s of padding, which would hold "
                                 f"an unsettled state. Skip this demo or pass a later end_s.")
        else:
            t_s = s / control_hz if times is None else float(times[s])
            if end < t_s - 1e-9:
                raise ValueError(f"{clip_id}: end_s={end} is before the settled start ({t_s:.3f} s)")
            if start < t_s - 1e-9:  # padding needed: hold state s instead of the unsettled first state
                if info["robot_joint_speed_max"] > robot_speed_tol:
                    raise ValueError(f"{clip_id}: the clip needs {t_s - start:.2f} s of padding, but at the settled "
                                     f"start state {s} ({t_s:.2f} s) robot joint {info['robot_joint_fastest']} moves "
                                     f"at {info['robot_joint_speed_max']:.3f} rad/s (> {robot_speed_tol}); padding "
                                     f"would freeze a moving arm. Skip this demo or pass an end_s that needs no "
                                     f"padding.")
                settle["padding_state"], t_pad = s, t_s
    settle["settle_skip_s"] = round(settle.get("time_s") or 0.0, 6)
    s_use = settle["padding_state"]
    q_eff = qpos[s_use:] if s_use else qpos
    times_eff = None if times is None else (times[s_use:] - times[s_use] if s_use else times)
    mocap_eff = None if mocap is None else ((mocap[0][s_use:], mocap[1][s_use:]) if s_use else mocap)
    opt = scene_option(hide_groups)
    os.makedirs(out_dir, exist_ok=True)
    final = {k: os.path.join(out_dir, clip_id + suf) for k, suf in
             (("mp4", ".mp4"), ("first", "_first.png"), ("sheet", "_sheet.png"), ("json", ".json"))}
    tmp = {k: os.path.join(out_dir, f".tmp{os.getpid()}_{clip_id}" + os.path.basename(v)[len(clip_id):])
           for k, v in final.items()}
    sheet_idx = set(np.linspace(0, frames - 1, 8).round().astype(int).tolist())
    body_id = {n: b for b, n in enumerate(names)}
    track = {"pos": {n: [] for n in obj.values()}, "touch": {n: [] for n in obj.values()},
             "in_view": {n: [] for n in obj.values()}, "art": {n: [] for _, n in arts}, "art_info": art_info,
             "supports": [], "pairs": [], "min_dist": [], "min_pair": [], "penetrating": [],
             "support_pos": {0: {}, -1: {}},
             "object_of_body": {names[b]: idx["label"][b] for b in range(model.nbody) if idx["root_of"][b] >= 0},
             "gripper_bodies": [names[b] for b in range(model.nbody) if idx["grip"][b]]}
    per_obj = {n: {"center_world": [], "pixel": [], "depth_m": [], "in_view": []} for n in obj.values()}
    frame_info = {"t_episode_s": [], "source_index": [], "interpolated": []}
    contacts_per_frame, cams, sheet = [], [], {}
    renderer, writer = None, None
    try:
        renderer = mujoco.Renderer(model, height, width)
        writer = imageio.get_writer(tmp["mp4"], fps=fps, codec="libx264", macro_block_size=16,
                                    ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"])
        for k in range(frames):
            t = start + k / fps
            te = t - t_pad if s_use else t  # time from the first state that may be shown
            i, a, kind = bracket(te, len(q_eff), control_hz, times_eff)
            data.qpos[:] = qpos_at(q_eff, te, control_hz, quats, times_eff)
            if mocap_eff is not None:
                data.mocap_pos[:], data.mocap_quat[:] = mocap_at(mocap_eff, te, control_hz, times_eff)
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)  # also runs collision detection -> data.contact
            cam = camera_model(model, data, cam_id, width, height)
            cams.append(cam)
            renderer.update_scene(data, camera=cam_id, scene_option=opt)
            frame = renderer.render()
            writer.append_data(frame)
            if k in sheet_idx:
                sheet[k] = frame
            interp = kind == "inside" and 1e-6 < a < 1 - 1e-6
            frame_info["t_episode_s"].append(round(t, 6))
            frame_info["source_index"].append(round(s_use + i + a, 6))
            frame_info["interpolated"].append(bool(interp))
            fc = frame_contacts(model, data, idx, touch_tol_m, penetration_tol_m)
            contacts_per_frame.append([[p[0], p[1], round(d * 1000, 3)] for p, d in sorted(fc["touching"].items())])
            track["supports"].append({obj[r]: s for r, s in fc["supports"].items()})
            track["pairs"].append(fc["pairs"])
            track["min_dist"].append(fc["min_dist"])
            track["min_pair"].append(fc["min_pair"])
            track["penetrating"].append(fc["penetrating"])
            if k in (0, frames - 1):  # positions of the non-free bodies named in supports (for place_on / on)
                for sset in fc["supports"].values():
                    for nm in sset:
                        b = body_id.get(nm, -1)
                        if b >= 0 and nm not in track["pos"]:
                            track["support_pos"][0 if k == 0 else -1][nm] = data.xpos[b].tolist()
            for b, n in obj.items():
                p = data.xpos[b].copy()
                u, v, depth = project_depth(p, cam)
                inside = bool(depth > 0 and 0 <= u < width and 0 <= v < height)
                track["pos"][n].append(p.tolist())
                track["touch"][n].append(fc["touch"].get(b, set()))
                track["in_view"][n].append(inside)
                per_obj[n]["center_world"].append(_r(p, 5))
                per_obj[n]["pixel"].append([round(u, 2), round(v, 2)] if depth > 0 else None)
                per_obj[n]["depth_m"].append(round(depth, 4))
                per_obj[n]["in_view"].append(inside)
            for j, n in arts:
                track["art"][n].append(float(data.qpos[model.jnt_qposadr[j]]))
        writer.close()
        writer = None
        reader = imageio.get_reader(tmp["mp4"])
        try:
            n_dec = reader.count_frames()
            first = reader.get_data(0)  # decoded frame 0: the image training is conditioned on (audit L3)
        finally:
            reader.close()
        if n_dec != frames:
            raise RuntimeError(f"encoded video decodes to {n_dec} frames, want {frames}")
        imageio.imwrite(tmp["first"], first)
        contact_sheet(sheet, tmp["sheet"], fps=fps)

        facts = compute_facts(track, 1.0 / fps, max(0.0, t_pad - start),
                              dict(touch_tol_m=touch_tol_m, penetration_tol_m=penetration_tol_m,
                                   joint_speed_tol=joint_speed_tol, finger_groups=finger_groups,
                                   settle_skip_s=settle["settle_skip_s"]))
        cam0 = cams[0]
        moves = any(np.max(np.abs(np.subtract(c["position"], cam0["position"]))) > 1e-9 or
                    np.max(np.abs(np.subtract(c["rotation_world_from_camera"],
                                              cam0["rotation_world_from_camera"]))) > 1e-9 for c in cams)
        meta = {
            "schema_version": SCHEMA_VERSION, "renderer": "simclip v2", "mujoco_version": mujoco.__version__,
            "id": clip_id,
            "video": {"fps": fps, "frames": frames, "width": width, "height": height, "camera": camera,
                      "file": clip_id + ".mp4",
                      "first_png": "frame 0 decoded from the .mp4 (the training conditioning image)"},
            "episode": {"num_states": int(len(qpos)), "control_hz": control_hz, "duration_s": round(duration, 6),
                        "clip_start_s": round(start, 4), "clip_end_s": round(end, 4), "settle": settle,
                        "settle_skip_s": settle["settle_skip_s"]},
            "state_checks": checks,
            "settings": {"gripper_prefixes": list(gripper_prefixes), "robot_prefixes": list(robot_prefixes),
                         "finger_groups": finger_groups, "hide_groups": list(hide_groups), "touch_tol_m": touch_tol_m,
                         "penetration_tol_m": penetration_tol_m, "joint_speed_tol": joint_speed_tol,
                         "settle_speed_tol": settle_speed_tol, "robot_speed_tol": robot_speed_tol},
            "camera": cam0, "camera_moves": bool(moves), "camera_per_frame": cams if moves else None,
            "frames": frame_info,
            "objects": per_obj,
            "articulation_values": {n: [round(x, 6) for x in v] for n, v in track["art"].items()},
            "contacts": contacts_per_frame,
            "min_contact_per_frame": [None if d is None else [p[0], p[1], round(d * 1000, 3)]
                                      for d, p in zip(track["min_dist"], track["min_pair"])],
            "facts": facts,
        }
        with open(tmp["json"], "w") as fh:
            json.dump(meta, fh)
        for k in ("mp4", "first", "sheet", "json"):  # the JSON last: its presence means the clip is complete
            os.replace(tmp[k], final[k])
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        for p in tmp.values():
            if os.path.exists(p):
                os.remove(p)
    return {"id": clip_id, "mp4": final["mp4"], "json": final["json"], "facts": facts,
            "clip_start_s": round(start, 3), "state_checks": checks}


def control_hz_from_env_args(env_args_json, default=None):
    """Control rate stored by robosuite-based datasets (MimicGen, LIBERO) in data.attrs['env_args']."""
    hz = json.loads(env_args_json).get("env_kwargs", {}).get("control_freq", default)
    if hz is None:
        raise ValueError("control_freq not found")
    return float(hz)


# ----------------------------------------------------------------------------------------------- manifest
def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_CHECKER = None


def checker():
    """check_dataset.py of THIS folder (loaded by path, so a v1 copy on sys.path cannot be picked up instead)."""
    global _CHECKER
    if _CHECKER is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_dataset.py")
        spec = importlib.util.spec_from_file_location("simclip_v2_check_dataset", path)
        _CHECKER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CHECKER)
    return _CHECKER


MANIFEST_FIELDS = ("schema_version", "id", "video", "source", "task", "episode_key", "split", "camera",
                   "clip_start_s", "evidence_type", "facts", "scene_text", "action_text", "prompt", "claims",
                   "prompt_made_by", "visual_review", "sidecar_sha1", "video_sha1")


def manifest_line_v2(root, video_relpath, source, task, episode_key, split, camera, scene_text, action_text, claims,
                     prompt_made_by, evidence_type="sim_state", visual_review=None, clip_id=None, clip_start_s=None,
                     extra=None, max_penetration_mm=None):
    """One line of a v2 manifest (*.jsonl; the source of truth; the CSVs are derived from it by check_dataset.py).

    root: dataset root; video_relpath: the video relative to root (ID.json and ID_first.png lie next to it).
    episode_key: unique per recorded episode, shared by both cameras and all windows (e.g. 'mimicgen/stack_d0/demo_17').
    split: 'train', 'val' or 'test'. claims: [{"type", "object", "target"}, ...] (see check_dataset.CLAIM_RULES_DOC).
    evidence_type: 'sim_state' (facts are read from ID.json) or 'no_state' (facts null; needs a passing visual review).
    visual_review: None or {"result": "pass" | "fail", "reviewer": str, "note": str}.
    extra: additional fields; they may not replace a schema field.
    Raises ValueError if the line fails any check that needs no video decoding (schema, placeholders, prompt
    composition, facts, claims, penetration). An entry that only needs a visual review is returned normally."""
    root = os.path.expanduser(root)
    video_path = os.path.join(root, video_relpath)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(video_path)
    clip_id = clip_id or os.path.splitext(os.path.basename(video_relpath))[0]
    sidecar = os.path.splitext(video_path)[0] + ".json"
    facts, sidecar_sha1 = None, None
    if os.path.isfile(sidecar):
        sidecar_sha1 = sha1_file(sidecar)
        if evidence_type == "sim_state":
            with open(sidecar) as fh:
                meta = json.load(fh)
            facts = meta["facts"]
            cs = round(meta["episode"]["clip_start_s"], 3)
            if clip_start_s is not None and abs(clip_start_s - cs) > 5e-4:
                raise ValueError(f"clip_start_s={clip_start_s} differs from ID.json ({cs})")
            clip_start_s = cs
    elif evidence_type == "sim_state":
        raise FileNotFoundError(f"sim_state clip without ID.json: {sidecar}")
    line = {"schema_version": SCHEMA_VERSION, "id": clip_id, "video": video_relpath, "source": source, "task": task,
            "episode_key": episode_key, "split": split, "camera": camera, "clip_start_s": clip_start_s,
            "evidence_type": evidence_type, "facts": facts, "scene_text": scene_text, "action_text": action_text,
            "prompt": f"{scene_text} {action_text}", "claims": [dict(c) for c in claims],
            "prompt_made_by": prompt_made_by, "visual_review": visual_review, "sidecar_sha1": sidecar_sha1,
            "video_sha1": sha1_file(video_path)}
    if extra:
        clash = sorted(set(extra) & set(MANIFEST_FIELDS))
        if clash:
            raise ValueError(f"extra may not replace schema fields {clash}")
        line.update(extra)
    chk = checker()
    problems, review, notes = chk.validate_line(
        line, chk.MAX_PENETRATION_MM if max_penetration_mm is None else max_penetration_mm)
    if problems:
        raise ValueError(f"manifest line {clip_id} fails: " + "; ".join(problems))
    return line


def manifest_line(clip_id, video_relpath, source, task, demo, camera, summary, scene_text, action_text,
                  prompt_made_by, extra=None):
    """Version-1 manifest line, kept only so old imports work. check_dataset.py v2 rejects it (no schema_version 2);
    use manifest_line_v2."""
    line = {"id": clip_id, "video": video_relpath, "source": source, "task": task, "demo": demo, "camera": camera,
            "clip_start_s": summary["clip_start_s"], "facts": summary["facts"], "scene_text": scene_text,
            "action_text": action_text, "prompt": f"{scene_text} {action_text}".strip(),
            "prompt_made_by": prompt_made_by, "checks": {}}
    if extra:
        line.update(extra)
    return line
