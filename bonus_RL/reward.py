"""Reward of the bonus track: the formula, and the two reward back ends that the trainer can use.

The graders are Sol 6.2 and Claude (vlm_reward.py). They can run on another computer than the trainer, so the
trainer exchanges files with them:
  the trainer writes   <run>/reward_io/it<k>_<nonce>/sheet_<i>.jpg  and, last,  request.json
                       (sheet = generated frames with the simulation frames of the condition at the same times)
  the grader writes    <run>/reward_io/it<k>_<nonce>/rewards.json   (python3 vlm_reward.py serve ...)
Formula of the midway report, for one grader: s_k in {0, 1, 2} (no / minor / severe violation) for the checks count,
force, shape, contact and z in {0, 1} for the task,
    r = z - (2 s_count^2 + s_force^2 + s_shape^2 + s_contact^2) / 4,        r in [-5, 1].
"""
import json, math, os, time, uuid

CHECKS4 = ["count", "force", "shape", "contact"]
CHECKS = CHECKS4 + ["task"]


def reward_from_grades(g):
    """r = z - (2 s_count^2 + s_force^2 + s_shape^2 + s_contact^2) / 4 for one set of grades."""
    return g["task"] - (2 * g["count"] ** 2 + g["force"] ** 2 + g["shape"] ** 2 + g["contact"] ** 2) / 4.0


def rank(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx, sy = math.sqrt(sum((a - mx) ** 2 for a in rx)), math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sx * sy) if sx > 0 and sy > 0 else float("nan")


class RewardTimeout(RuntimeError):
    pass


def checked_results(results):
    """The results of one rewards.json, with reward, mean_grades and parsed computed again from the graders' grades.
    The file is written by another computer, so its numbers are not taken over as they are: only complete sets of
    valid grades count (s_k in {0, 1, 2} for the four checks, z in {0, 1} for the task), and a reward in the file
    that differs from the value computed here is an error."""
    out = []
    for res in results:
        graders = res.get("graders") if isinstance(res, dict) else None
        if not isinstance(graders, list):
            raise ValueError("rewards.json: a result without the list of graders")
        sets = []
        for g in graders:
            grades = g.get("grades") if isinstance(g, dict) else None
            if grades is None:                           # this grader gave no valid answer
                continue
            ok = (isinstance(grades, dict) and all(type(grades.get(c)) is int for c in CHECKS)
                  and all(grades[c] in (0, 1, 2) for c in CHECKS4) and grades["task"] in (0, 1))
            if not ok:
                raise ValueError(f"rewards.json: grades that are not valid: {grades!r}")
            sets.append(grades)
        rs = [reward_from_grades(s) for s in sets]
        reward, sent = (sum(rs) / len(rs) if rs else None), res.get("reward")
        same = (sent is None and reward is None) or (type(sent) in (int, float) and reward is not None
                                                     and abs(sent - reward) < 1e-9)
        if not same:
            raise ValueError(f"rewards.json: reward {sent!r} does not follow from its grades (computed here: {reward!r})")
        out.append({**res, "reward": reward, "parsed": len(rs),
                    "mean_grades": {c: sum(s[c] for s in sets) / len(rs) for c in CHECKS} if rs else None})
    return out


class ExternalReward:
    """Rewards from the graders, through files in <run>/reward_io (see the module text)."""

    def __init__(self, run_dir, conditions_dir, poll=5.0, timeout_h=12.0):
        self.io, self.cond_dir, self.poll, self.timeout = os.path.join(run_dir, "reward_io"), conditions_dir, poll, timeout_h * 3600
        os.makedirs(self.io, exist_ok=True)
        os.chmod(self.io, 0o700)                         # requests and answers: this user only

    def submit(self, paths, row, it):
        """Write the sheets and the request of one group; returns at once. The graders work while the trainer goes on."""
        from sheets import make_pair_sheet
        nonce = uuid.uuid4().hex[:8]
        d = os.path.join(self.io, f"it{it:04d}_{nonce}")          # a new folder per attempt; nothing is deleted
        os.makedirs(d, mode=0o700)
        sim = os.path.join(self.cond_dir, row["sim_frames"])       # strip of 11 simulation frames (make_conditions.py)
        names = [os.path.basename(make_pair_sheet(p, sim, os.path.join(d, f"sheet_{i}.jpg"))) for i, p in enumerate(paths)]
        req = {"it": it, "id": row["id"], "prompt": row["prompt"], "sheets": names, "layout": "pairs", "nonce": nonce,
               "created": time.time()}
        with open(os.path.join(d, "request.json.tmp"), "w") as f:
            json.dump(req, f)
        os.replace(os.path.join(d, "request.json.tmp"), os.path.join(d, "request.json"))   # complete requests only
        return {"dir": d, "nonce": nonce, "n": len(paths), "t0": time.time()}

    def collect(self, handle):
        """Wait for rewards.json of a submitted group and return its results (one dict per video)."""
        answer = os.path.join(handle["dir"], "rewards.json")
        while not os.path.exists(answer):
            if time.time() - handle["t0"] > self.timeout:
                raise RewardTimeout(f"no rewards for {handle['dir']} after {self.timeout / 3600:.1f} h "
                                    f"(is 'vlm_reward.py serve' running?)")
            time.sleep(self.poll)
        with open(answer) as f:
            res = json.load(f)
        assert res["nonce"] == handle["nonce"] and len(res["results"]) == handle["n"], "rewards.json does not match the request"
        return checked_results(res["results"])

    def grade_group(self, paths, row, it):
        return self.collect(self.submit(paths, row, it))


class MotionReward:
    """Test reward without any grader (for checking the training loop only): mean absolute difference between
    consecutive frames, in units of the 0-255 pixel range. Not a physics reward."""

    def submit(self, paths, row, it):
        import numpy as np
        from sheets import read_frames
        out = []
        for p in paths:
            f = np.stack(read_frames(p)[0]).astype(np.float32)
            out.append({"reward": float(np.abs(f[1:] - f[:-1]).mean()), "mean_grades": None, "parsed": 1, "graders": []})
        return out

    def collect(self, handle):
        return handle

    def grade_group(self, paths, row, it):
        return self.collect(self.submit(paths, row, it))
