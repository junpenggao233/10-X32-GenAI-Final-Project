"""Per-demo duration, episode events and end-state facts for local LIBERO files (whole episodes, episode seconds).

Used (1) to choose demos: a clip of the last 5 s is clean when nothing was touched or moved before clip start + 0.5 s;
(2) to validate the structured claims of each task (object/target body names) against what happens in the demos.

The episode starts after the initial settling states (render_libero.settle_index; times are relative to that start).
Per demo: settle_states_dropped, settled, duration_s, first_contact_s / contact_body (gripper touches a non-robot, non-support body),
first_motion_s / motion_of (free object moves > 1 cm or a non-robot joint changes > 0.01), and over the episode:
moved_cm, lift_cm (per free object), grasp_s ([first, last] time both fingers touch the object), joint_change
(end - start per non-robot joint), end_contacts (body pairs touching in the last state, one of them a free object,
no robot body). Contacts count only at distance <= 1 mm; gripper = bodies starting with gripper0_ or robot0_right_hand.

Usage: python events_stats.py FILE.hdf5 ... ; writes ~/sim_video/data/libero/events/<suite>__<task>.json
"""
import json
import os
import sys

import h5py
import mujoco
import numpy as np

import libero_common as lc
import render_libero as rl
import simclip

LEFT = ("gripper0_leftfinger", "gripper0_finger_joint1_tip")
RIGHT = ("gripper0_rightfinger", "gripper0_finger_joint2_tip")


def episode_facts(model, qpos, hz):
    data = mujoco.MjData(model)
    names = [simclip.body_name(model, b) for b in range(model.nbody)]
    is_robot = np.array([n.startswith(rl.ROBOT_START) for n in names])
    roots = simclip.free_object_roots(model)
    root_of = simclip.object_root_of_body(model, roots)
    arts = simclip.articulated_joints(model, rl.ROBOT_PREFIXES)
    left = {b for b in range(model.nbody) if names[b] in LEFT}
    right = {b for b in range(model.nbody) if names[b] in RIGHT}
    p0 = None
    moved = {names[r]: 0.0 for r in roots}
    lift = {names[r]: 0.0 for r in roots}
    grasp = {}
    j0 = [float(data.qpos[model.jnt_qposadr[j]]) for j, _ in arts]
    end_contacts = set()
    for i in range(len(qpos)):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        p = np.array([data.xpos[r] for r in roots])
        if i == 0:
            p0 = p
            j0 = [float(data.qpos[model.jnt_qposadr[j]]) for j, _ in arts]
        for k, r in enumerate(roots):
            moved[names[r]] = max(moved[names[r]], float(np.linalg.norm(p[k] - p0[k])) * 100)
            lift[names[r]] = max(lift[names[r]], float(p[k, 2] - p0[k, 2]) * 100)
        touch_l, touch_r = set(), set()
        last = i == len(qpos) - 1
        for c in data.contact[:data.ncon]:
            if c.dist > rl.CONTACT_DIST:
                continue
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            for g, o in ((b1, b2), (b2, b1)):
                if root_of[o] >= 0:
                    if g in left:
                        touch_l.add(root_of[o])
                    if g in right:
                        touch_r.add(root_of[o])
            if last and not is_robot[b1] and not is_robot[b2] and (root_of[b1] >= 0 or root_of[b2] >= 0):
                a = names[root_of[b1]] if root_of[b1] >= 0 else names[b1]
                b = names[root_of[b2]] if root_of[b2] >= 0 else names[b2]
                if a != b:
                    end_contacts.add(tuple(sorted((a, b))))
        for r in touch_l & touch_r:
            g = grasp.setdefault(names[r], [i / hz, i / hz])
            g[1] = i / hz
    jc = {n: round(float(data.qpos[model.jnt_qposadr[j]]) - j0[k], 4) for k, (j, n) in enumerate(arts)}
    return {"moved_cm": {k: round(v, 2) for k, v in moved.items()}, "lift_cm": {k: round(v, 2) for k, v in lift.items()},
            "grasp_s": grasp, "joint_change": jc, "end_contacts": sorted(list(p) for p in end_contacts)}


def main():
    out_dir = os.path.join(lc.DATA_ROOT, "events")
    os.makedirs(out_dir, exist_ok=True)
    for fn in sys.argv[1:]:
        rel = "/".join(fn.split("/")[-2:])
        out = os.path.join(out_dir, rel.replace("/", "__").replace(".hdf5", ".json"))
        res = {}
        with h5py.File(fn, "r") as f:
            instr, hz, bddl = lc.task_info(f)
            for k in lc.demo_keys(f):
                g = f["data"][k]
                states = g["states"][()]
                # each demo's own XML: fixed furniture may be placed differently per demo (not part of qpos)
                model = simclip.load_model(g.attrs["model_file"], cameras={})
                qpos = states[:, 1:1 + model.nq]
                i0, settled = rl.settle_index(model, qpos)  # drop initial settling (same rule as rendering)
                qpos = qpos[i0:]
                ev = rl.episode_events(model, qpos, hz)
                ev["settle_states_dropped"], ev["settled"] = i0, settled
                ev["duration_s"] = (len(qpos) - 1) / hz
                ev.update(episode_facts(model, qpos, hz))
                res[k] = ev
        json.dump({"file": rel, "instruction": instr, "bddl": bddl, "control_hz": hz, "demos": res},
                  open(out, "w"), indent=0)
        print(rel, len(res), flush=True)


if __name__ == "__main__":
    main()
