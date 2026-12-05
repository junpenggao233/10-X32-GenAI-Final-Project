"""Record ALOHA scripted episodes with ACT's UNMODIFIED simulation code (tonyzhaozh/act: ee_sim_env.py, sim_env.py,
scripted_policy.py, constants.py, utils.py) and the versions of the ACT paper (MuJoCo 2.3.3, dm_control 1.0.9).

Runs ONLY in the isolated environment ~/sim_video/third_party/aloha_env (Python 3.10; approved for this
purpose). Rendering of clips stays in ~/sim_video/.venv (render_aloha_scripted.py).

The loop below is record_sim_episodes.main() line by line (end-effector rollout of the scripted policy, gripper
joints replaced by the commanded gripper positions, replay of this joint trajectory in the joint-space environment),
with three additions that do not change the physics:
  - np.random.seed(seed) before each episode (ACT samples object poses with the global np.random),
  - the full MuJoCo state qpos (robots AND objects) is recorded after reset and after every control step, for both
    the end-effector rollout and the replay,
  - camera images are not computed (Physics.render returns zeros; ACT's observations only store them).
Modules that ACT imports but does not use for simulation (IPython, matplotlib, torch) are replaced by empty stubs.

Success: ACT's rule (maximum reward == 4) AND our end-state rule in the last state of the stage:
  transfer_cube: only left-arm fingers touch the cube, the cube does not touch the table, cube height >= 0.10 m
  insertion: both objects held off the table (reward >= 2 in the last state) and peg-socket centre distance
             <= 0.11 m (peg tip >= 1 cm inside the socket; peg and socket half lengths 0.06 m)

Output per episode: OUT/<task>/episode_XXX.hdf5 with qpos/qvel (replay, ACT's recorded episode: states 0..399),
qpos_ee/qvel_ee (end-effector rollout, states 0..399), action (400 x 14), reward (401), ee_reward (400),
object_start, attrs: xml (flattened joint-space scene, for rendering), seed, flags, versions.

Usage:
    MUJOCO_GL=egl nice -n 10 ~/sim_video/third_party/aloha_env/bin/python record_act_mj233.py \
        --task insertion --episodes 0-69 --out ~/sim_video/data/aloha/scripted_mj233
"""
import argparse
import os
import re
import sys
import time
import types

import h5py
import numpy as np

ACT_DIR = os.path.expanduser("~/sim_video/third_party/act-main")
ASSETS = os.path.join(ACT_DIR, "assets")


def install_stubs():
    """Empty modules for imports that ACT's simulation files do not need (IPython.embed, plotting, torch dataset)."""
    ipy = types.ModuleType("IPython")
    ipy.embed = lambda *a, **k: None
    mpl = types.ModuleType("matplotlib")
    plt = types.ModuleType("matplotlib.pyplot")
    mpl.pyplot = plt
    torch = types.ModuleType("torch")
    tu = types.ModuleType("torch.utils")
    tud = types.ModuleType("torch.utils.data")
    tud.Dataset, tud.TensorDataset, tud.DataLoader = object, object, object
    torch.utils, tu.data = tu, tud
    for name, mod in {"IPython": ipy, "matplotlib": mpl, "matplotlib.pyplot": plt, "torch": torch,
                      "torch.utils": tu, "torch.utils.data": tud}.items():
        sys.modules.setdefault(name, mod)


install_stubs()
sys.path.insert(0, ACT_DIR)
import mujoco  # noqa: E402
import dm_control  # noqa: E402
from dm_control import mujoco as dm_mujoco  # noqa: E402


def _no_render(self, height=240, width=320, *args, **kwargs):
    return np.zeros((height, width, 3), np.uint8)


dm_mujoco.Physics.render = _no_render  # images only; physics untouched

from constants import PUPPET_GRIPPER_POSITION_NORMALIZE_FN, SIM_TASK_CONFIGS  # noqa: E402
from ee_sim_env import make_ee_sim_env  # noqa: E402
from sim_env import make_sim_env, BOX_POSE  # noqa: E402
from scripted_policy import PickAndTransferPolicy, InsertionPolicy  # noqa: E402

TASKS = {"transfer_cube": ("sim_transfer_cube_scripted", PickAndTransferPolicy, "bimanual_viperx_transfer_cube.xml"),
         "insertion": ("sim_insertion_scripted", InsertionPolicy, "bimanual_viperx_insertion.xml")}


def flatten_xml(name, assets=ASSETS):
    """Same as aloha_sim.flatten_xml: includes expanded, file= paths absolute (for rendering with simclip)."""
    def expand(fname):
        with open(os.path.join(assets, fname)) as fh:
            text = fh.read()
        text = re.sub(r"<\?xml[^>]*\?>", "", text)
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        text = re.sub(r"</?mujocoinclude>", "", text)
        return re.sub(r'<include\s+file="([^"]+)"\s*/>', lambda m: expand(m.group(1)), text)

    xml = expand(name)
    return re.sub(r'file="([^"/][^"]*)"', lambda m: f'file="{os.path.join(assets, m.group(1))}"', xml)


def contact_pairs(physics):
    out = set()
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        out.add((physics.model.id2name(c.geom1, "geom"), physics.model.id2name(c.geom2, "geom")))
    return out


def end_state_success(physics, task, act_success):
    pairs = contact_pairs(physics)
    pairs = pairs | {(b, a) for a, b in pairs}  # order-free
    xpos = physics.named.data.xpos
    if task == "transfer_cube":
        left = any(a == "red_box" and b.startswith("vx300s_left/") and "finger" in b for a, b in pairs)
        right = any(a == "red_box" and b.startswith("vx300s_right/") for a, b in pairs)
        table = ("red_box", "table") in pairs
        return bool(act_success and left and not right and not table and xpos["box"][2] >= 0.10)
    sockets = [f"socket-{i}" for i in range(1, 5)]
    held = (any(("red_peg", f"vx300s_right/10_{s}_gripper_finger") in pairs for s in ("left", "right"))
            and any((s, f"vx300s_left/10_{f}_gripper_finger") in pairs for s in sockets for f in ("left", "right"))
            and ("red_peg", "table") not in pairs and not any((s, "table") in pairs for s in sockets))
    dist = float(np.linalg.norm(xpos["peg"] - xpos["socket"]))
    return bool(act_success and held and dist <= 0.11)


def run_episode(task, seed):
    task_name, policy_cls, xml_name = TASKS[task]
    episode_len = SIM_TASK_CONFIGS[task_name]["episode_len"]
    np.random.seed(seed)

    # --- record_sim_episodes.main: end-effector rollout
    env = make_ee_sim_env(task_name)
    ts = env.reset()
    episode = [ts]
    qpos_ee, qvel_ee = [env.physics.data.qpos.copy()], [env.physics.data.qvel.copy()]
    policy = policy_cls(False)
    for step in range(episode_len):
        action = policy(ts)
        ts = env.step(action)
        episode.append(ts)
        qpos_ee.append(env.physics.data.qpos.copy())
        qvel_ee.append(env.physics.data.qvel.copy())
    ee_reward = np.array([ts.reward for ts in episode[1:]])
    ee_success = bool(np.max(ee_reward) == env.task.max_reward)
    ee_end = end_state_success(env.physics, task, ee_success)

    joint_traj = [ts.observation["qpos"] for ts in episode]
    gripper_ctrl_traj = [ts.observation["gripper_ctrl"] for ts in episode]
    for joint, ctrl in zip(joint_traj, gripper_ctrl_traj):
        joint[6] = PUPPET_GRIPPER_POSITION_NORMALIZE_FN(ctrl[0])
        joint[6 + 7] = PUPPET_GRIPPER_POSITION_NORMALIZE_FN(ctrl[2])
    subtask_info = episode[0].observation["env_state"].copy()
    del env, episode, policy

    # --- replay of the joint trajectory in the joint-space environment
    env = make_sim_env(task_name)
    BOX_POSE[0] = subtask_info
    ts = env.reset()
    episode_replay = [ts]
    qpos, qvel = [env.physics.data.qpos.copy()], [env.physics.data.qvel.copy()]
    for t in range(len(joint_traj)):
        ts = env.step(joint_traj[t])
        episode_replay.append(ts)
        qpos.append(env.physics.data.qpos.copy())
        qvel.append(env.physics.data.qvel.copy())
    reward = np.array([ts.reward for ts in episode_replay[1:]])
    success = bool(np.max(reward) == env.task.max_reward)
    end = end_state_success(env.physics, task, success)

    n = episode_len  # ACT keeps 400 time steps
    return {"task": task, "seed": seed, "xml": flatten_xml(xml_name), "qpos": np.array(qpos[:n]),
            "qvel": np.array(qvel[:n]), "qpos_ee": np.array(qpos_ee[:n]), "qvel_ee": np.array(qvel_ee[:n]),
            "action": np.array(joint_traj[:n]), "reward": reward, "ee_reward": ee_reward,
            "object_start": np.array(subtask_info), "success": success, "ee_success": ee_success,
            "end_success": end, "ee_end_success": ee_end, "control_hz": 50.0}


def save_episode(ep, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        for k in ("qpos", "qvel", "qpos_ee", "qvel_ee", "action", "reward", "ee_reward", "object_start"):
            f.create_dataset(k, data=ep[k])
        for k in ("xml", "task", "seed", "success", "ee_success", "end_success", "ee_end_success", "control_hz"):
            f.attrs[k] = ep[k]
        f.attrs["sim"] = True
        f.attrs["source"] = "ACT (tonyzhaozh/act) unmodified ee_sim_env/sim_env/scripted_policy, record_act_mj233.py"
        f.attrs["mujoco_version"] = mujoco.__version__
        f.attrs["dm_control_version"] = dm_control.__version__ if hasattr(dm_control, "__version__") else "1.0.9"
        f.attrs["numpy_version"] = np.__version__


def parse_range(items):
    out = []
    for s in items:
        if "-" in s:
            a, b = s.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--episodes", nargs="+", required=True, help="e.g. 0-69 or 0 1 2")
    p.add_argument("--seed_base", type=int, default=None, help="seed = seed_base + episode (1000 / 2000)")
    p.add_argument("--out", default=os.path.expanduser("~/sim_video/data/aloha/scripted_mj233"))
    a = p.parse_args()
    base = a.seed_base if a.seed_base is not None else {"transfer_cube": 1000, "insertion": 2000}[a.task]
    for e in parse_range(a.episodes):
        t0 = time.time()
        ep = run_episode(a.task, base + e)
        path = os.path.join(a.out, a.task, f"episode_{e:03d}.hdf5")
        save_episode(ep, path)
        print(f"{a.task} {e:03d} seed {base + e} start {np.round(ep['object_start'][:2], 3).tolist()} "
              f"ACT ee/replay {int(ep['ee_success'])}/{int(ep['success'])} "
              f"end ee/replay {int(ep['ee_end_success'])}/{int(ep['end_success'])} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
