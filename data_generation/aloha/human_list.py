"""Choose the human ALOHA episodes to convert and write one action text per episode (no rendering). Runs in
~/sim_video/.venv. Every chosen clip's sheet must still be viewed after conversion (visual_review).

Per episode (lerobot/aloha_sim_transfer_cube_human; 14 joint values at 50 Hz, no cube state):
  window      : convert_aloha_human.choose_window (grasp and release >= 0.5 s inside the 5-s window)
  tool points : forward kinematics of both arms from the recorded joint values (joint-space ALOHA XML, MuJoCo),
                tool point = gripper_link origin + R (0.1347, 0, -0.002) m (the point the ACT scripts steer)
  checks      : right gripper still closed on something 0.5 s after the grasp (state > 0.35; empty closed ~0.2),
                left gripper holding at the window end (state > 0.35), right tool point rises >= 3 cm between grasp and
                handover ("lifts"), left gripper opens inside the window or was already open ("opens" / "open"),
                right tool point moves >= 3 cm to +x (to the right) between release and window end ("moves back")
Episodes that fail the holding checks are dropped. The first 42 passing episodes are "use", the next one "spare".
Writes ~/sim_video/data/aloha/human_list.json.
"""
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aloha_sim as A  # noqa: E402
import convert_aloha_human as H  # noqa: E402

OUT = os.path.expanduser("~/sim_video/data/aloha/human_list.json")
USE = 42
TOOL = np.array([0.1347, 0.0, -0.002])


def tool_points(model, data, state):
    gl = [model.body("vx300s_left/gripper_link").id, model.body("vx300s_right/gripper_link").id]
    out = np.zeros((len(state), 2, 3))
    for k, s in enumerate(state):
        q = np.zeros(model.nq)
        gL, gR = A.gripper_unnormalize(s[6]), A.gripper_unnormalize(s[13])
        q[:16] = np.concatenate([s[:6], [gL, -gL], s[7:13], [gR, -gR]])
        q[16:19], q[19] = [0.0, 0.5, 0.02], 1.0
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for i, b in enumerate(gl):
            out[k, i] = data.xpos[b] + data.xmat[b].reshape(3, 3) @ TOOL
    return out


def action_text(opens_in_window, lifts, moves_back):
    t = "The right arm closes its gripper on the red cube, "
    t += "lifts it and carries it toward the left arm. " if lifts else "and carries it toward the left arm. "
    t += ("The left arm opens its gripper and closes it on the cube, then the right gripper opens"
          if opens_in_window else "The left arm brings its open gripper to the cube and closes it, then the right gripper opens")
    t += (" and the right arm moves back to the right, leaving the red cube held by the left arm."
          if moves_back else " and lets go, leaving the red cube held by the left arm.")
    return t


def main():
    data_tab, eps = H.load_table()
    model = mujoco.MjModel.from_xml_string(A.flatten_xml("bimanual_viperx_transfer_cube.xml"))
    data = mujoco.MjData(model)
    rows = []
    for e in sorted(eps.episode_index.tolist()):
        d = data_tab[data_tab.episode_index == e].sort_values("frame_index")
        s, act = np.stack(d["observation.state"].values), np.stack(d["action"].values)
        ev = H.events_from_joints(s, act)
        win = H.choose_window(ev, len(d))
        row = {"episode": e, "events": ev}
        if win is None:
            row["status"] = "fail: window"
            rows.append(row)
            continue
        start, end = win
        k = lambda t: min(len(s) - 1, max(0, int(round(t * 50))))
        tp = tool_points(model, data, s)
        right_holds = s[k(ev["t_grasp"] + 0.5), 13] > 0.35
        left_holds_end = s[k(end), 6] > 0.35
        rise = tp[k(ev["t_grasp"]):k(ev["t_handover"]) + 1, 1, 2].max() - tp[k(ev["t_grasp"]), 1, 2]
        back = tp[k(end), 1, 0] - tp[k(ev["t_release"]), 1, 0]
        opens_in = ev["t_left_open"] >= start + 0.2
        row.update({"window": [round(start, 3), round(end, 3)], "right_state_after_grasp": round(float(s[k(ev["t_grasp"] + 0.5), 13]), 3),
                    "left_state_at_end": round(float(s[k(end), 6]), 3), "right_tool_rise_m": round(float(rise), 3),
                    "right_tool_back_m": round(float(back), 3), "left_opens_in_window": bool(opens_in)})
        if not (right_holds and left_holds_end):
            row["status"] = "fail: holding check"
        else:
            row["status"] = "pass"
            row["action_text"] = action_text(opens_in, rise >= 0.03, back >= 0.03)
        rows.append(row)
    passing = [r for r in rows if r["status"] == "pass"]
    for i, r in enumerate(passing):
        r["status"] = "use" if i < USE else "spare" if i == USE else "extra"
    with open(OUT, "w") as fh:
        json.dump(rows, fh, indent=1)
    texts = {}
    for r in passing:
        texts.setdefault(r["action_text"], []).append(r["episode"])
    print(f"{len(rows)} episodes: window fail {sum(r['status'] == 'fail: window' for r in rows)}, holding fail "
          f"{sum(r['status'] == 'fail: holding check' for r in rows)}, pass {len(passing)} "
          f"(use {sum(r['status'] == 'use' for r in rows)}, spare {[r['episode'] for r in rows if r['status'] == 'spare']}, "
          f"extra {[r['episode'] for r in rows if r['status'] == 'extra']})")
    for t, es in texts.items():
        print(f"  {len(es)} episodes {es}: {t}")
    print("->", OUT)


if __name__ == "__main__":
    main()
