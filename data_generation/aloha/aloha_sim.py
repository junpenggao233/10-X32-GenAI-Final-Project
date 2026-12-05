"""ALOHA bimanual simulation of the ACT paper (Zhao et al. 2023, GitHub tonyzhaozh/act), ported from dm_control to
plain MuJoCo, and a recorder for scripted episodes with the FULL joint state (robots and objects).

What is ported (same numbers and the same order of operations as the original files):
  ee_sim_env.py        end-effector environment: mocap bodies welded to both grippers, gripper position actuators
  sim_env.py           joint-space environment: position actuators on all 16 robot joints
  scripted_policy.py   PickAndTransferPolicy, InsertionPolicy (waypoints in end-effector space, linear interpolation)
  record_sim_episodes  1) roll out the scripted policy in the end-effector environment,
                       2) take the joint trajectory, replace the gripper joints by the commanded gripper positions,
                       3) replay this joint trajectory in the joint-space environment (this is the recorded episode),
                       4) success = maximum reward over the replay == 4 (task.max_reward).
  utils.py             sample_box_pose, sample_insertion_pose (uniform random placements, np.random)
dm_control details reproduced: control step DT = 0.02 s = 10 physics steps of 0.002 s, done as dm_control's
"legacy step" (mj_step2, mj_step x 9, mj_step1, so contacts and positions are up to date after each control step);
reset = mj_resetData, set the initial state, mj_forward with actuation disabled.
One deliberate change: MuJoCo 3.17 runs with the flag mjENBL_DIAGEXACT (see Physics); without it the scripted grasps
fail in most episodes (the original used MuJoCo 2.3.3, whose wheels do not exist for our Python 3.12).
Not ported: camera images (we render later from the recorded joint positions), pyquaternion (replaced by the two
quaternion formulas it is used for).

Recorded file per episode (HDF5): qpos (400, nq) = the 400 time steps ACT keeps (reset state + first 399 control
steps), qvel, action (400, 14), reward (401,) of the replay, ee_reward (400,) of the end-effector rollout, object
start pose, seed, success flags, and the flattened scene XML.

Usage:
    MUJOCO_GL=egl nice -n 10 ~/sim_video/.venv/bin/python aloha_sim.py --task transfer_cube --episodes 0 1 \
        --out ~/sim_video/data/aloha/scripted
"""
import argparse
import os
import re
import time

import h5py
import mujoco
import numpy as np

ACT_DIR = os.path.expanduser("~/sim_video/third_party/act-main")
ASSETS = os.path.join(ACT_DIR, "assets")

# ------------------------------------------------------------------------------------------- constants.py (ACT)
DT = 0.02
EPISODE_LEN = 400
START_ARM_POSE = [0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239, 0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239]
PUPPET_GRIPPER_POSITION_OPEN = 0.05800
PUPPET_GRIPPER_POSITION_CLOSE = 0.01844


def gripper_normalize(x):
    return (x - PUPPET_GRIPPER_POSITION_CLOSE) / (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE)


def gripper_unnormalize(x):
    return x * (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE) + PUPPET_GRIPPER_POSITION_CLOSE


TASKS = {
    "transfer_cube": {"ee_xml": "bimanual_viperx_ee_transfer_cube.xml", "xml": "bimanual_viperx_transfer_cube.xml",
                      "objects": ["red_box_joint"]},
    "insertion": {"ee_xml": "bimanual_viperx_ee_insertion.xml", "xml": "bimanual_viperx_insertion.xml",
                  "objects": ["red_peg_joint", "blue_socket_joint"]},
}


# ------------------------------------------------------------------------------------------- utils.py (ACT)
def sample_box_pose():
    ranges = np.vstack([[0.0, 0.2], [0.4, 0.6], [0.05, 0.05]])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])
    return np.concatenate([cube_position, [1, 0, 0, 0]])


def sample_insertion_pose():
    ranges = np.vstack([[0.1, 0.2], [0.4, 0.6], [0.05, 0.05]])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])
    peg_pose = np.concatenate([peg_position, [1, 0, 0, 0]])
    ranges = np.vstack([[-0.2, -0.1], [0.4, 0.6], [0.05, 0.05]])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])
    socket_pose = np.concatenate([socket_position, [1, 0, 0, 0]])
    return peg_pose, socket_pose


# ------------------------------------------------------------------------------------------- scene XML
def flatten_xml(name, assets=ASSETS):
    """The scene as ONE XML string: <include> elements replaced by the included file's content (without the
    <mujocoinclude> wrapper), and every file= path made absolute (simclip needs an XML string with existing paths)."""
    def expand(fname):
        with open(os.path.join(assets, fname)) as fh:
            text = fh.read()
        text = re.sub(r"<\?xml[^>]*\?>", "", text)
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        text = re.sub(r"</?mujocoinclude>", "", text)
        return re.sub(r'<include\s+file="([^"]+)"\s*/>', lambda m: expand(m.group(1)), text)

    xml = expand(name)
    xml = re.sub(r'file="([^"/][^"]*)"', lambda m: f'file="{os.path.join(assets, m.group(1))}"', xml)
    return xml


def joint_qposadr(model, joint):
    return int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)])


# ------------------------------------------------------------------------------------------- physics (dm_control)
class Physics:
    """The parts of dm_control's mujoco.Physics + control.Environment that ACT uses.

    diagexact: use the exact diagonal of the constraint matrix A = J M^-1 J^T for the constraint regularization
    (MuJoCo flag mjENBL_DIAGEXACT) instead of the approximation from body_invweight0. Measured with MuJoCo 3.17:
    with the approximation the scripted policy succeeds in only 3/20 transfer episodes and 0/20 insertion episodes
    (seeds 5000-5019; the cube slips out of the gripper); with the exact diagonal in 50/50 and 50/50 (seeds
    5000-5049), matching the
    original ACT setup (MuJoCo 2.3.3), where the scripted policy almost always succeeds."""

    def __init__(self, xml, diagexact=True):
        self.model = mujoco.MjModel.from_xml_string(xml)
        if diagexact:
            self.model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
        self.data = mujoco.MjData(self.model)
        n = DT / self.model.opt.timestep
        assert abs(n - round(n)) < 1e-6, n
        self.n_sub_steps = int(round(n))
        self.geom_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(self.model.ngeom)]

    def forward_without_actuation(self):
        m = self.model
        old = m.opt.disableflags
        m.opt.disableflags = old | int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        mujoco.mj_forward(m, self.data)
        m.opt.disableflags = old

    def reset(self, init_fn):
        """control.Environment.reset: reset_context() { mj_resetData; init; } then forward (actuation disabled)."""
        mujoco.mj_resetData(self.model, self.data)
        self.forward_without_actuation()
        init_fn(self)
        self.forward_without_actuation()

    def step(self):
        """dm_control legacy step of n_sub_steps physics steps."""
        mujoco.mj_step2(self.model, self.data)
        if self.n_sub_steps > 1:
            mujoco.mj_step(self.model, self.data, self.n_sub_steps - 1)
        mujoco.mj_step1(self.model, self.data)
        if not np.all(np.isfinite(self.data.qpos)):
            raise FloatingPointError("non-finite qpos")

    def contact_pairs(self):
        d = self.data
        return {(self.geom_names[c.geom1], self.geom_names[c.geom2]) for c in d.contact[:d.ncon]}


def qpos14(physics):
    """ACT observation 'qpos': 6 arm joints + normalized gripper, for left then right arm."""
    q = physics.data.qpos
    return np.concatenate([q[:6], [gripper_normalize(q[6])], q[8:14], [gripper_normalize(q[14])]])


# ------------------------------------------------------------------------------------------- rewards (ACT)
def reward_transfer_cube(pairs):
    touch_left_gripper = ("red_box", "vx300s_left/10_left_gripper_finger") in pairs
    touch_right_gripper = ("red_box", "vx300s_right/10_right_gripper_finger") in pairs
    touch_table = ("red_box", "table") in pairs
    reward = 0
    if touch_right_gripper:
        reward = 1
    if touch_right_gripper and not touch_table:
        reward = 2
    if touch_left_gripper:
        reward = 3
    if touch_left_gripper and not touch_table:
        reward = 4
    return reward


def reward_insertion(pairs):
    sockets = [f"socket-{i}" for i in range(1, 5)]
    touch_right_gripper = ("red_peg", "vx300s_right/10_right_gripper_finger") in pairs
    touch_left_gripper = any((s, "vx300s_left/10_left_gripper_finger") in pairs for s in sockets)
    peg_touch_table = ("red_peg", "table") in pairs
    socket_touch_table = any((s, "table") in pairs for s in sockets)
    peg_touch_socket = any(("red_peg", s) in pairs for s in sockets)
    pin_touched = ("red_peg", "pin") in pairs
    reward = 0
    if touch_left_gripper and touch_right_gripper:
        reward = 1
    if touch_left_gripper and touch_right_gripper and (not peg_touch_table) and (not socket_touch_table):
        reward = 2
    if peg_touch_socket and (not peg_touch_table) and (not socket_touch_table):
        reward = 3
    if pin_touched:
        reward = 4
    return reward


REWARD = {"transfer_cube": reward_transfer_cube, "insertion": reward_insertion}


# ------------------------------------------------------------------------------------------- scripted_policy.py
def quat_mul(a, b):
    """Hamilton product of quaternions (w, x, y, z), as pyquaternion's Quaternion.__mul__."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_axis_deg(axis, degrees):
    """pyquaternion Quaternion(axis=..., degrees=...)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    h = np.radians(degrees) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * axis])


class BasePolicy:
    def __init__(self, inject_noise=False):
        self.inject_noise = inject_noise
        self.step_count = 0
        self.left_trajectory = None
        self.right_trajectory = None

    @staticmethod
    def interpolate(curr, nxt, t):
        f = (t - curr["t"]) / (nxt["t"] - curr["t"])
        return (curr["xyz"] + (nxt["xyz"] - curr["xyz"]) * f, curr["quat"] + (nxt["quat"] - curr["quat"]) * f,
                curr["gripper"] + (nxt["gripper"] - curr["gripper"]) * f)

    def __call__(self, obs):
        if self.step_count == 0:
            self.generate_trajectory(obs)
        if self.left_trajectory[0]["t"] == self.step_count:
            self.curr_left_waypoint = self.left_trajectory.pop(0)
        next_left = self.left_trajectory[0]
        if self.right_trajectory[0]["t"] == self.step_count:
            self.curr_right_waypoint = self.right_trajectory.pop(0)
        next_right = self.right_trajectory[0]
        lx, lq, lg = self.interpolate(self.curr_left_waypoint, next_left, self.step_count)
        rx, rq, rg = self.interpolate(self.curr_right_waypoint, next_right, self.step_count)
        if self.inject_noise:
            lx = lx + np.random.uniform(-0.01, 0.01, lx.shape)
            rx = rx + np.random.uniform(-0.01, 0.01, rx.shape)
        self.step_count += 1
        return np.concatenate([lx, lq, [lg], rx, rq, [rg]])


class PickAndTransferPolicy(BasePolicy):
    def generate_trajectory(self, obs):
        init_r, init_l = obs["mocap_pose_right"], obs["mocap_pose_left"]
        box_xyz = np.array(obs["env_state"])[:3]
        gripper_pick_quat = quat_mul(init_r[3:], quat_axis_deg([0.0, 1.0, 0.0], -60))
        meet_left_quat = quat_axis_deg([1.0, 0.0, 0.0], 90)
        meet_xyz = np.array([0, 0.5, 0.25])
        self.left_trajectory = [
            {"t": 0, "xyz": init_l[:3], "quat": init_l[3:], "gripper": 0},  # sleep
            {"t": 100, "xyz": meet_xyz + np.array([-0.1, 0, -0.02]), "quat": meet_left_quat, "gripper": 1},  # approach meet position
            {"t": 260, "xyz": meet_xyz + np.array([0.02, 0, -0.02]), "quat": meet_left_quat, "gripper": 1},  # move to meet position
            {"t": 310, "xyz": meet_xyz + np.array([0.02, 0, -0.02]), "quat": meet_left_quat, "gripper": 0},  # close gripper
            {"t": 360, "xyz": meet_xyz + np.array([-0.1, 0, -0.02]), "quat": np.array([1, 0, 0, 0]), "gripper": 0},  # move left
            {"t": 400, "xyz": meet_xyz + np.array([-0.1, 0, -0.02]), "quat": np.array([1, 0, 0, 0]), "gripper": 0},  # stay
        ]
        self.right_trajectory = [
            {"t": 0, "xyz": init_r[:3], "quat": init_r[3:], "gripper": 0},  # sleep
            {"t": 90, "xyz": box_xyz + np.array([0, 0, 0.08]), "quat": gripper_pick_quat, "gripper": 1},  # approach the cube
            {"t": 130, "xyz": box_xyz + np.array([0, 0, -0.015]), "quat": gripper_pick_quat, "gripper": 1},  # go down
            {"t": 170, "xyz": box_xyz + np.array([0, 0, -0.015]), "quat": gripper_pick_quat, "gripper": 0},  # close gripper
            {"t": 200, "xyz": meet_xyz + np.array([0.05, 0, 0]), "quat": gripper_pick_quat, "gripper": 0},  # approach meet position
            {"t": 220, "xyz": meet_xyz, "quat": gripper_pick_quat, "gripper": 0},  # move to meet position
            {"t": 310, "xyz": meet_xyz, "quat": gripper_pick_quat, "gripper": 1},  # open gripper
            {"t": 360, "xyz": meet_xyz + np.array([0.1, 0, 0]), "quat": gripper_pick_quat, "gripper": 1},  # move to right
            {"t": 400, "xyz": meet_xyz + np.array([0.1, 0, 0]), "quat": gripper_pick_quat, "gripper": 1},  # stay
        ]


class InsertionPolicy(BasePolicy):
    def generate_trajectory(self, obs):
        init_r, init_l = obs["mocap_pose_right"], obs["mocap_pose_left"]
        peg_xyz = np.array(obs["env_state"])[:3]
        socket_xyz = np.array(obs["env_state"])[7:10]
        q_right = quat_mul(init_r[3:], quat_axis_deg([0.0, 1.0, 0.0], -60))
        q_left = quat_mul(init_r[3:], quat_axis_deg([0.0, 1.0, 0.0], 60))  # (sic: ACT uses the right init pose)
        meet_xyz = np.array([0, 0.5, 0.15])
        lift_right = 0.00715
        self.left_trajectory = [
            {"t": 0, "xyz": init_l[:3], "quat": init_l[3:], "gripper": 0},  # sleep
            {"t": 120, "xyz": socket_xyz + np.array([0, 0, 0.08]), "quat": q_left, "gripper": 1},  # approach
            {"t": 170, "xyz": socket_xyz + np.array([0, 0, -0.03]), "quat": q_left, "gripper": 1},  # go down
            {"t": 220, "xyz": socket_xyz + np.array([0, 0, -0.03]), "quat": q_left, "gripper": 0},  # close gripper
            {"t": 285, "xyz": meet_xyz + np.array([-0.1, 0, 0]), "quat": q_left, "gripper": 0},  # approach meet position
            {"t": 340, "xyz": meet_xyz + np.array([-0.05, 0, 0]), "quat": q_left, "gripper": 0},  # insertion
            {"t": 400, "xyz": meet_xyz + np.array([-0.05, 0, 0]), "quat": q_left, "gripper": 0},  # insertion
        ]
        self.right_trajectory = [
            {"t": 0, "xyz": init_r[:3], "quat": init_r[3:], "gripper": 0},  # sleep
            {"t": 120, "xyz": peg_xyz + np.array([0, 0, 0.08]), "quat": q_right, "gripper": 1},  # approach
            {"t": 170, "xyz": peg_xyz + np.array([0, 0, -0.03]), "quat": q_right, "gripper": 1},  # go down
            {"t": 220, "xyz": peg_xyz + np.array([0, 0, -0.03]), "quat": q_right, "gripper": 0},  # close gripper
            {"t": 285, "xyz": meet_xyz + np.array([0.1, 0, lift_right]), "quat": q_right, "gripper": 0},  # approach meet
            {"t": 340, "xyz": meet_xyz + np.array([0.05, 0, lift_right]), "quat": q_right, "gripper": 0},  # insertion
            {"t": 400, "xyz": meet_xyz + np.array([0.05, 0, lift_right]), "quat": q_right, "gripper": 0},  # insertion
        ]


POLICY = {"transfer_cube": PickAndTransferPolicy, "insertion": InsertionPolicy}


# ------------------------------------------------------------------------------------------- one episode
def object_adrs(model, task):
    return [joint_qposadr(model, j) for j in TASKS[task]["objects"]]


def run_episode(task, seed, inject_noise=False):
    """record_sim_episodes.main for one episode. Returns a dict with the recorded replay and flags."""
    np.random.seed(seed)
    reward_fn = REWARD[task]

    # 1) end-effector rollout of the scripted policy (ee_sim_env.py)
    ee = Physics(flatten_xml(TASKS[task]["ee_xml"]))
    if task == "transfer_cube":
        poses = [sample_box_pose()]
    else:
        poses = list(sample_insertion_pose())
    obj_adr = object_adrs(ee.model, task)

    def init_ee(p):
        p.data.qpos[:16] = START_ARM_POSE
        p.data.mocap_pos[0] = [-0.31718881, 0.5, 0.29525084]
        p.data.mocap_quat[0] = [1, 0, 0, 0]
        p.data.mocap_pos[1] = [0.31718881, 0.49999888, 0.29525084]
        p.data.mocap_quat[1] = [1, 0, 0, 0]
        c = PUPPET_GRIPPER_POSITION_CLOSE
        p.data.ctrl[:] = [c, -c, c, -c]
        for adr, pose in zip(obj_adr, poses):
            p.data.qpos[adr:adr + 7] = pose

    ee.reset(init_ee)

    def ee_obs():
        return {"mocap_pose_left": np.concatenate([ee.data.mocap_pos[0], ee.data.mocap_quat[0]]).copy(),
                "mocap_pose_right": np.concatenate([ee.data.mocap_pos[1], ee.data.mocap_quat[1]]).copy(),
                "env_state": ee.data.qpos[16:].copy()}

    obs0 = ee_obs()
    policy = POLICY[task](inject_noise)
    joint_traj = [qpos14(ee)]
    gripper_ctrl = [ee.data.ctrl.copy()]
    qpos_ee, qvel_ee = [ee.data.qpos.copy()], [ee.data.qvel.copy()]
    ee_reward = []
    obs = obs0
    for _ in range(EPISODE_LEN):
        a = policy(obs)
        ee.data.mocap_pos[0], ee.data.mocap_quat[0] = a[:3], a[3:7]
        ee.data.mocap_pos[1], ee.data.mocap_quat[1] = a[8:11], a[11:15]
        gl, gr = gripper_unnormalize(a[7]), gripper_unnormalize(a[15])
        ee.data.ctrl[:] = [gl, -gl, gr, -gr]
        ee.step()
        ee_reward.append(reward_fn(ee.contact_pairs()))
        joint_traj.append(qpos14(ee))
        gripper_ctrl.append(ee.data.ctrl.copy())
        qpos_ee.append(ee.data.qpos.copy())
        qvel_ee.append(ee.data.qvel.copy())
        obs = ee_obs()
    ee_success = max(ee_reward) == 4
    ee_end = end_state_success(ee, task, ee_success)

    # 2) replace the gripper joints by the commanded gripper positions
    for joint, ctrl in zip(joint_traj, gripper_ctrl):
        joint[6] = gripper_normalize(ctrl[0])
        joint[13] = gripper_normalize(ctrl[2])
    env_state0 = obs0["env_state"]

    # 3) replay in the joint-space environment (sim_env.py)
    xml = flatten_xml(TASKS[task]["xml"])
    sim = Physics(xml)

    def init_sim(p):
        mujoco.mj_resetData(p.model, p.data)  # inner reset_context of InsertionTask/TransferCubeTask
        p.forward_without_actuation()
        p.data.qpos[:16] = START_ARM_POSE
        p.data.ctrl[:] = START_ARM_POSE
        p.data.qpos[16:] = env_state0
        p.forward_without_actuation()

    sim.reset(init_sim)
    names = lambda m: [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    assert names(sim.model) == names(ee.model)  # same qpos layout: the EE states can be rendered with this XML
    qpos = [sim.data.qpos.copy()]
    qvel = [sim.data.qvel.copy()]
    reward = []
    for action in joint_traj:  # 401 actions (ACT: "this will increase episode length by 1")
        g_l, g_r = gripper_unnormalize(action[6]), gripper_unnormalize(action[13])
        sim.data.ctrl[:] = np.concatenate([action[:6], [g_l, -g_l], action[7:13], [g_r, -g_r]])
        sim.step()
        reward.append(reward_fn(sim.contact_pairs()))
        qpos.append(sim.data.qpos.copy())
        qvel.append(sim.data.qvel.copy())
    success = max(reward) == 4
    end = end_state_success(sim, task, success)

    # 4) ACT keeps 400 time steps: states 0..399 and actions 0..399 (we also keep the EE rollout's states 0..399)
    n = EPISODE_LEN
    return {"task": task, "seed": seed, "xml": xml, "qpos": np.array(qpos[:n]), "qvel": np.array(qvel[:n]),
            "qpos_ee": np.array(qpos_ee[:n]), "qvel_ee": np.array(qvel_ee[:n]), "action": np.array(joint_traj[:n]),
            "reward": np.array(reward), "ee_reward": np.array(ee_reward), "object_start": env_state0,
            "success": bool(success), "ee_success": bool(ee_success), "end_success": bool(end),
            "ee_end_success": bool(ee_end), "control_hz": 1.0 / DT}


def end_state_success(p, task, act_success):
    """Stricter than ACT's "maximum reward == 4": the task is also done in the LAST state.
    transfer_cube: only the left fingers touch the cube, the cube is off the table and >= 10 cm high.
    insertion: ACT success (peg touched the pin) and at the end both objects are held off the table and the peg tip is
    >= 1 cm inside the socket (centre distance <= 0.11 m; peg half length 0.06 m, socket half length 0.06 m)."""
    pairs = p.contact_pairs()
    d = p.data
    if task == "transfer_cube":
        left = ("red_box", "vx300s_left/10_left_gripper_finger") in pairs or \
               ("red_box", "vx300s_left/10_right_gripper_finger") in pairs
        right = any(a == "red_box" and b.startswith("vx300s_right/") for a, b in pairs)
        table = ("red_box", "table") in pairs
        return bool(left and not right and not table and d.body("box").xpos[2] >= 0.10)
    held = reward_insertion(pairs) >= 2
    dist = np.linalg.norm(d.body("peg").xpos - d.body("socket").xpos)
    return bool(act_success and held and dist <= 0.11)


def save_episode(ep, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        for k in ("qpos", "qvel", "qpos_ee", "qvel_ee", "action", "reward", "ee_reward", "object_start"):
            f.create_dataset(k, data=ep[k])
        f.attrs["xml"] = ep["xml"]
        for k in ("task", "seed", "success", "ee_success", "end_success", "ee_end_success", "control_hz"):
            f.attrs[k] = ep[k]
        f.attrs["sim"] = True
        f.attrs["source"] = "ACT (tonyzhaozh/act) scripted policy, ported to MuJoCo 3 without dm_control"
        f.attrs["mujoco_version"] = mujoco.__version__
        f.attrs["mujoco_flags"] = "enableflags |= mjENBL_DIAGEXACT"


def load_episode(path):
    with h5py.File(path, "r") as f:
        ep = {k: f[k][()] for k in f.keys()}
        ep.update({k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()})
    return ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--seed_base", type=int, default=None, help="seed = seed_base + episode (default per task)")
    p.add_argument("--out", default=os.path.expanduser("~/sim_video/data/aloha/scripted"))
    a = p.parse_args()
    base = a.seed_base if a.seed_base is not None else {"transfer_cube": 1000, "insertion": 2000}[a.task]
    for e in a.episodes:
        t0 = time.time()
        ep = run_episode(a.task, base + e)
        path = os.path.join(a.out, a.task, f"episode_{e:03d}.hdf5")
        save_episode(ep, path)
        print(f"{a.task} episode {e} seed {base + e}: ACT success ee/replay={ep['ee_success']}/{ep['success']} "
              f"end-state success ee/replay={ep['ee_end_success']}/{ep['end_success']} "
              f"{time.time() - t0:.1f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
