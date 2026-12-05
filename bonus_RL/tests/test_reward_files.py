"""Checks of the file exchange between the trainer (reward.py) and the reward worker (vlm_reward.py).
CPU, a few seconds, no grader is called:  python tests/test_reward_files.py

1. Folder names that could change a shell command are refused (vlm_reward.checked_path).
2. A .jsonl file whose last line was cut off is repaired before new rows are appended (vlm_reward.complete_lines).
3. One pass of the worker on a run folder of this computer, with stand-in graders: the request is answered, a request
   that names a file which is not a sheet gets no answer, and a folder with a `;` in its name is left out.
4. The trainer computes the reward again from the grades (reward.checked_results): a correct answer is accepted, an
   answer whose reward does not follow from its grades is refused, and so are grades outside their sets.
5. The stored answers of the main run (results/grpo_main/reward_details.jsonl), if present, all pass this check and
   give the stored rewards.
"""
import argparse, json, os, stat, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))             # the folder of the RL code
import reward as R
import vlm_reward as V

passed = []


def check(name, ok):
    assert ok, name
    passed.append(name)


def refused(fn, *args):
    try:
        fn(*args)
    except (ValueError, AssertionError):
        return True
    return False


# 1. folder names
for good in ["/data/run_1/reward_io/it0001_ab12cd34", "~/runs/lr=1e-4,seed:0", "runs/a+b@c%d-e.f"]:
    check(f"accepted {good}", V.checked_path(good) == good)
for bad in ["a b", "a;rm -rf x", "$(id)", "`id`", "a'b", 'a"b', "a|b", "a&b", "a>b", "a\nb", "a/../b", "", "a*b", "{a,b}"]:
    check(f"refused {bad!r}", refused(V.checked_path, bad))
check("host name starting with - refused", refused(V.Files, "-oProxyCommand=x"))
check("host name with a space refused", refused(V.Files, "host name"))
check("usual host names accepted", V.Files("user@10.0.0.1").remote == "user@10.0.0.1" and V.Files().remote is None)

with tempfile.TemporaryDirectory(prefix="rewardtest_") as tmp:
    # 2. cut-off last line
    p = os.path.join(tmp, "out.jsonl")
    with open(p, "w") as f:
        f.write('{"id": "a"}\n{"id": "b"}\n{"id": "c", "rew')
    rows = V.complete_lines(p)
    check("complete rows are returned", [r["id"] for r in rows] == ["a", "b"])
    check("the cut-off part is removed from the file", open(p).read() == '{"id": "a"}\n{"id": "b"}\n')
    check("a missing file gives no rows", V.complete_lines(os.path.join(tmp, "none.jsonl")) == [])

    # 3. one pass of the worker with stand-in graders
    grades = {"count": 1, "force": 0, "shape": 2, "contact": 0, "task": 0}          # r = 0 - (2 + 0 + 4 + 0) / 4 = -1.5
    def stand_in(items, graders, workers, layout="pairs", **_):
        one = {"reward": R.reward_from_grades(grades), "parsed": len(graders),
               "mean_grades": {c: float(grades[c]) for c in R.CHECKS},
               "graders": [{"grader": g, "grades": dict(grades), "notes": "", "seconds": 0.0, "error": ""} for g in graders]}
        return {it[0]: dict(one) for it in items}
    V.grade_many = stand_in
    run = os.path.join(tmp, "run")
    ext = R.ExternalReward(run, tmp)
    check("reward_io is readable and writable by this user only", stat.S_IMODE(os.stat(ext.io).st_mode) == 0o700)

    def request(name, sheets, nonce):
        d = os.path.join(ext.io, name)
        os.makedirs(d)
        for s in ["sheet_0.jpg", "sheet_1.jpg"]:
            open(os.path.join(d, s), "wb").write(b"not a real image")
        json.dump({"it": 1, "id": "x", "prompt": "p", "sheets": sheets, "layout": "pairs", "nonce": nonce},
                  open(os.path.join(d, "request.json"), "w"))
        return d
    good_d = request("it0001_ab12cd34", ["sheet_0.jpg", "sheet_1.jpg"], "ab12cd34")
    open(os.path.join(tmp, "secret.jpg"), "wb").write(b"private")
    bad_d = request("it0002_ab12cd35", ["sheet_0.jpg", "../../../secret.jpg"], "ab12cd35")
    odd_d = request("it0003_a;b", ["sheet_0.jpg", "sheet_1.jpg"], "ab12cd36")
    a = argparse.Namespace(run_dir=run, remote=None, cache=os.path.join(tmp, "cache"), poll=0.1, workers=1,
                           graders="sol,claude", once=True, parallel=1)
    V.cmd_serve(a)
    check("the request is answered", os.path.exists(os.path.join(good_d, "rewards.json")))
    check("no temporary file is left", not os.path.exists(os.path.join(good_d, "rewards.json.tmp")))
    check("a request that names another file is not answered", not os.path.exists(os.path.join(bad_d, "rewards.json")))
    check("a folder with ; in its name is left out", not os.path.exists(os.path.join(odd_d, "rewards.json")))

    # 4. the trainer's check of an answer
    handle = {"dir": good_d, "nonce": "ab12cd34", "n": 2, "t0": 0.0}
    res = ext.collect(handle)
    check("collect returns the recomputed reward", [r["reward"] for r in res] == [-1.5, -1.5] and res[0]["parsed"] == 2)
    answer = json.load(open(os.path.join(good_d, "rewards.json")))
    answer["results"][0]["reward"] = 1.0                 # a reward that its grades do not give
    json.dump(answer, open(os.path.join(good_d, "rewards.json"), "w"))
    check("a reward that does not follow from its grades is refused", refused(ext.collect, handle))
    for wrong in [{**grades, "count": 3}, {**grades, "task": 2}, {**grades, "force": 1.0}, {**grades, "shape": True},
                  {k: v for k, v in grades.items() if k != "contact"}]:
        one = [{"reward": -1.5, "graders": [{"grader": "sol", "grades": wrong}]}]
        check(f"grades {wrong} are refused", refused(R.checked_results, one))
    none = R.checked_results([{"reward": None, "graders": [{"grader": "sol", "grades": None}]}])
    check("a video without valid grades has no reward", none[0]["reward"] is None and none[0]["parsed"] == 0)
    check("a wrong nonce is refused", refused(ext.collect, {**handle, "nonce": "00000000"}))

# 5. the stored answers of the main run
stored = os.path.join(HERE, "..", "results", "grpo_main", "reward_details.jsonl")
if os.path.exists(stored):
    n = 0
    for line in open(stored):
        graded = json.loads(line)["graded"]
        again = R.checked_results(graded)
        assert [g["reward"] for g in graded] == [g["reward"] for g in again], "a stored reward is not reproduced"
        n += len(graded)
    check(f"{n} stored rewards of the main run follow from their grades", n > 0)

print(f"{len(passed)} checks passed")
