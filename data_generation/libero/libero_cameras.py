"""Our 'threequarter' camera for LIBERO scenes, placed relative to the robot base and the table height.

simclip's default threequarter was made for robosuite's table (top z = 0.80 m, robot base x = -0.56 m):
eye - target = (0.95, -0.75, 0.43) m, target 0.36 m in front of the base and 0.25 m above the table top.
LIBERO tables have other heights (kitchen 0.90 m, living room about 0.42 m, study about 0.87 m) and the objects
lie farther from the base, so we place the target at base_x + FWD and z_table + UP and use a similar but shorter
eye offset (objects are smaller than robosuite cubes' scenes), mirrored to +y when side = +1 (used when furniture
on the -y side hides the objects). Per-family overrides (side, offset) are chosen after looking at test frames.

z_table is estimated as the lowest initial height of the free objects' body origins (their bases rest on the table).
"""
import re

import mujoco
import numpy as np

import libero_common  # noqa: F401  (adds simclip to sys.path, sets the asset mapping)
import simclip

FWD = 0.45      # m, target in front of the robot base (along +x)
UP = 0.15       # m, target above the table top
OFFSET = np.array([0.80, -0.62, 0.40])  # eye - target for side = -1 (simclip's robosuite camera: 0.95, -0.75, 0.43)


def scene_reference(model, qpos0):
    """(robot base position, estimated table-top height, free-object centers) at the first state."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos0
    mujoco.mj_forward(model, data)
    base = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")].copy()
    objs = np.array([data.xpos[b] for b in simclip.free_object_roots(model)])
    return base, float(objs[:, 2].min()), objs


def threequarter(base, z_table, side=-1, fwd=FWD, up=UP, fovy=45.0, offset=OFFSET):
    target = np.array([base[0] + fwd, 0.0, z_table + up])
    off = np.array(offset, float)
    if side == 1:
        off[1] = -off[1]  # mirror to the +y side
    eye = target + off
    return dict(eye=[round(float(v), 3) for v in eye], target=[round(float(v), 3) for v in target], fovy=fovy)


def set_camera_fovy(xml, name, fovy):
    """Set the vertical field of view (deg) of camera `name` in an MJCF string (used for LIBERO's agentview in
    study scenes: at 832x480 the default 45 deg shows dark parts of the desk mesh at the bottom corners)."""
    pat = re.compile(r'<camera ([^>]*?)name="' + re.escape(name) + r'"([^>]*?)(/?)>')
    m = pat.search(xml)
    if m is None:
        raise ValueError(f"camera {name} not in xml")
    attrs = re.sub(r'\s*fovy="[^"]*"', "", m.group(1) + 'name="' + name + '"' + m.group(2))
    return xml[:m.start()] + f'<camera {attrs.strip()} fovy="{fovy}"{m.group(3)}>' + xml[m.end():]


def occluded_objects(model, qpos, eye, robot_prefixes=("robot", "gripper", "mount")):
    """Names of free objects whose center is hidden from `eye` by another body (ray cast on visual geoms,
    group 1; the robot is ignored because it moves)."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    roots = simclip.free_object_roots(model)
    root_of = simclip.object_root_of_body(model, roots)
    groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    eye = np.asarray(eye, float)
    hidden = []
    for b in roots:
        d = data.xpos[b] - eye
        dist = np.linalg.norm(d)
        gid = np.array([-1], dtype=np.int32)
        # ignore the robot: cast repeatedly, stepping past robot hits
        start = eye.copy()
        while True:
            h = mujoco.mj_ray(model, data, start, d / dist, groups, 1, -1, gid)
            if h < 0:
                break
            hb = int(model.geom_bodyid[gid[0]])
            name = simclip.body_name(model, hb)
            if root_of[hb] == b:
                break
            if any(name.startswith(p) for p in robot_prefixes):
                start = start + (h + 1e-3) * d / dist
                continue
            if np.linalg.norm(start + h * d / dist - eye) < dist - 0.03:
                hidden.append((simclip.body_name(model, b), name))
            break
    return hidden
