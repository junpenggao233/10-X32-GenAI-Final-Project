"""CPU test of the reuse rule of generate_videos.py; needs no model, no GPU and no video library.

    python3 track_A/tests/test_video_records.py

Part 1 tests reuse_decision (video_records.py) directly: no video, matching record, changed prompt, changed first
frame, changed setting, changed model folder, missing record, unreadable record.
Part 2 runs generate_videos.main() with stand-ins for torch, imageio and DiffSynth (the stand-in pipeline only
records its arguments and writes a small file) and checks what main() does: generate, reuse, stop with an error
that names the video (before the model is loaded), and generate again with --overwrite.
Everything is written into a temporary folder.
"""
import contextlib, io, json, os, sys, tempfile, types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))          # the track_A folder
from PIL import Image
import video_records as vr

checks = 0


def check(cond, what):
    global checks
    assert cond, what
    checks += 1


def png(path, value):
    Image.new("RGB", (8, 4), (value, 0, 0)).save(path)


SETTINGS = dict(steps=50, cfg=5.0, seed=0, frames=121, width=832, height=480, fps=24, tiled=True, quality=7)

# ------------------------------------------------------------------------------------------------- part 1
with tempfile.TemporaryDirectory() as d:
    first = os.path.join(d, "a_first.png"); png(first, 10)
    mp4 = os.path.join(d, "a_wan.mp4")
    rec = vr.make_record("prompt A", first, "/models/Wan2.2-TI2V-5B", "negative", **SETTINGS)
    check(vr.record_path(mp4) == os.path.join(d, "a_wan.record.json"), "record file name")
    check(vr.reuse_decision(mp4, rec) == ("generate", ""), "no video -> generate")
    open(mp4, "wb").write(b"video")
    dec, why = vr.reuse_decision(mp4, rec)
    check(dec == "conflict" and "no record" in why, f"video without record -> conflict ({why})")
    vr.write_record(mp4, rec)
    check(vr.reuse_decision(mp4, rec) == ("reuse", ""), "matching record -> reuse")
    dec, why = vr.reuse_decision(mp4, vr.make_record("prompt B", first, "/models/Wan2.2-TI2V-5B", "negative",
                                                     **SETTINGS))
    check(dec == "conflict" and why == "record differs in prompt_sha256", f"changed prompt ({why})")
    first2 = os.path.join(d, "b_first.png"); png(first2, 11)
    dec, why = vr.reuse_decision(mp4, vr.make_record("prompt A", first2, "/models/Wan2.2-TI2V-5B", "negative",
                                                     **SETTINGS))
    check(dec == "conflict" and why == "record differs in first_frame_sha256", f"changed first frame ({why})")
    dec, why = vr.reuse_decision(mp4, vr.make_record("prompt A", first, "/models/Wan2.2-TI2V-5B", "negative",
                                                     **{**SETTINGS, "seed": 1}))
    check(dec == "conflict" and why == "record differs in settings.seed", f"changed seed ({why})")
    dec, why = vr.reuse_decision(mp4, vr.make_record("prompt A", first, "/models/Wan2.2-TI2V-5B", "other negative",
                                                     **SETTINGS))
    check(dec == "conflict" and why == "record differs in settings.negative_prompt_sha256", f"negative ({why})")
    dec, why = vr.reuse_decision(mp4, vr.make_record("prompt A", first, "/models/Other-Model", "negative", **SETTINGS))
    check(dec == "conflict" and why == "record differs in model", f"changed model folder ({why})")
    open(vr.record_path(mp4), "w").write("{not json")
    dec, why = vr.reuse_decision(mp4, rec)
    check(dec == "conflict" and "unreadable record" in why, f"unreadable record ({why})")
    os.remove(mp4); vr.write_record(mp4, rec)
    check(vr.reuse_decision(mp4, rec) == ("generate", ""), "record without video -> generate")

# ------------------------------------------------------------------------------------------------- part 2
calls = {"load": 0, "pipe": []}


def fake_pipe(**kw):
    calls["pipe"].append(kw)
    return "video for " + kw["prompt"]


class FakePipeline:
    @staticmethod
    def from_pretrained(**kw):
        calls["load"] += 1
        return fake_pipe


class FakeReader:
    def count_frames(self):
        return 121

    def close(self):
        pass


torch = types.ModuleType("torch")
torch.bfloat16 = "bfloat16"
torch.set_num_threads = lambda n: None
torch.cuda = types.SimpleNamespace(get_device_name=lambda i: "no GPU (test)", reset_peak_memory_stats=lambda: None,
                                   max_memory_allocated=lambda: 0)
imageio = types.ModuleType("imageio")
imageio.get_reader = lambda path: FakeReader()
wan = types.ModuleType("diffsynth.pipelines.wan_video")
wan.ModelConfig = lambda path: path
wan.WanVideoPipeline = FakePipeline
data = types.ModuleType("diffsynth.utils.data")
data.save_video = lambda video, path, fps, quality: open(path, "w").write(video)
for name, mod in {"torch": torch, "imageio": imageio, "diffsynth": types.ModuleType("diffsynth"),
                  "diffsynth.pipelines": types.ModuleType("diffsynth.pipelines"), "diffsynth.pipelines.wan_video": wan,
                  "diffsynth.utils": types.ModuleType("diffsynth.utils"), "diffsynth.utils.data": data}.items():
    sys.modules[name] = mod
import generate_videos as gv


def run(d, prompts, *extra):
    """Run main() once; returns (exit message or None, number of model loads, number of pipe calls)."""
    pfile = os.path.join(d, "prompts.json")
    json.dump(prompts, open(pfile, "w"))
    load0, pipe0 = calls["load"], len(calls["pipe"])
    sys.argv = (["generate_videos.py", "--prompts", pfile, "--out", os.path.join(d, "out"), "--conditions", "c"]
                + list(extra))
    msg = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            gv.main()
        except SystemExit as e:
            msg = str(e.code)
    return msg, calls["load"] - load0, len(calls["pipe"]) - pipe0


with tempfile.TemporaryDirectory() as d:
    frames = {v: os.path.join(d, f"{v}_first.png") for v in ("x", "y")}
    png(frames["x"], 20); png(frames["y"], 30)
    for v in frames:
        open(os.path.join(d, f"{v}.mp4"), "w").write("simulated clip")
    gv.sources = lambda vid: (frames[vid], os.path.join(d, f"{vid}.mp4"))
    vid_x, vid_y = os.path.join(d, "out", "c", "x_wan.mp4"), os.path.join(d, "out", "c", "y_wan.mp4")
    P = {"x": {"c": "prompt x"}, "y": {"c": "prompt y"}}

    msg, loads, pipes = run(d, P)
    check(msg is None and pipes == 2 and os.path.exists(vr.record_path(vid_x))
          and os.path.exists(vr.record_path(vid_y)), "first run generates both videos and writes both records")
    kw = calls["pipe"][-1]
    check(kw["negative_prompt"] == gv.NEGATIVE and kw["seed"] == 0 and kw["num_inference_steps"] == 50
          and kw["cfg_scale"] == 5.0 and kw["tiled"] is True and kw["num_frames"] == 121, "pipe arguments")
    msg, loads, pipes = run(d, P)
    check(msg is None and pipes == 0, "second run with the same inputs reuses both videos")

    P2 = {"x": {"c": "prompt x, changed"}, "y": {"c": "prompt y"}}
    before = open(vid_x).read()
    msg, loads, pipes = run(d, P2)
    check(msg is not None and "c/x_wan.mp4" in msg and "prompt_sha256" in msg and "y_wan" not in msg,
          f"changed prompt stops with an error that names the video: {msg!r}")
    check(loads == 0 and pipes == 0 and open(vid_x).read() == before, "the model is not loaded and nothing changes")
    msg, loads, pipes = run(d, P2, "--overwrite")
    check(msg is None and pipes == 1 and calls["pipe"][-1]["prompt"] == "prompt x, changed"
          and open(vid_x).read() == "video for prompt x, changed", "--overwrite generates only the changed video")
    msg, loads, pipes = run(d, P2)
    check(msg is None and pipes == 0, "after --overwrite the new record matches")

    os.remove(vr.record_path(vid_y))
    msg, loads, pipes = run(d, P2)
    check(msg is not None and "c/y_wan.mp4: no record" in msg and loads == 0 and pipes == 0,
          f"video without record stops with an error that names it: {msg!r}")
    msg, loads, pipes = run(d, P2, "--overwrite")
    check(msg is None and pipes == 1 and calls["pipe"][-1]["prompt"] == "prompt y", "--overwrite regenerates it")

    png(frames["x"], 21)
    msg, loads, pipes = run(d, P2)
    check(msg is not None and "c/x_wan.mp4" in msg and "first_frame_sha256" in msg, f"changed first frame: {msg!r}")
    msg, loads, pipes = run(d, P2, "--seed", "1")
    check(msg is not None and msg.startswith("2 existing videos") and "settings.seed" in msg, f"changed seed: {msg!r}")

print(f"all {checks} checks passed")
