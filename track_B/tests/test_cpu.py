"""CPU tests of the pure functions (no GPU, no model, no data; a few seconds):  python tests/test_cpu.py

1. Order of the training clips: a permutation in every epoch, reproducible, different between epochs.
2. Random draws of a step: the time-step indices of steps 1, 2, 3 of the reported run (302, 35, 424 in its log).
3. Learning-rate schedule.
4. EMA: gamma for s = 0.1, the factors beta, a 3-step example computed by hand, and the weights of the average.
5. Gradient clipping: norm, then clip, equals torch.nn.utils.clip_grad_norm_.
6. Validation items: the evenly spaced rows and the noise of item (clip 0, time-step index 100) of the reported run.
7. LoRA layers: B = 0 gives the base layer; save and load give the same output.
8. Rule for another epoch.
9. Checkpoint: loads with torch.load(weights_only=True); a file with another object type is refused.
10. LoRA files: same bytes as wan_common.save_lora; a removed final file is written again from the checkpoint.
11. Reuse rule of generate_videos.py.
12. Cutting a log back to the step of a checkpoint.
Exit status 1 if a test fails.
"""
import json, math, os, sys, tempfile, traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))      # the track_B folder
import torch

torch.set_num_threads(4)
import data, flow_matching, train_lora as T, validate_lora as V, wan_common as W

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def clip_order():
    n = 3748
    p1, p2, p3 = (data.epoch_permutation(n, 0, e) for e in (1, 2, 3))
    assert all(sorted(p) == list(range(n)) for p in (p1, p2, p3))            # every clip once per epoch
    assert p1 != p2 and p2 != p3 and p1 != p3 and data.epoch_permutation(n, 1, 2) != p2
    assert p1 == torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    order = data.ClipOrder(n, 0)
    assert [order(s) for s in (1, n, n + 1, 2 * n, 2 * n + 1)] == [(1, p1[0]), (1, p1[-1]), (2, p2[0]), (2, p2[-1]), (3, p3[0])]
    fresh = data.ClipOrder(n, 0)                                                 # a resumed run computes the same
    assert all(fresh(s) == order(s) for s in range(4990, 5010))


@test
def step_draws():
    assert data.hashed_seed(0, 1) == int.from_bytes(__import__("hashlib").sha256(b"track_b:0:1").digest()[:8], "little") & (2 ** 63 - 1)
    ids = []
    for step in (1, 2, 3):
        torch.manual_seed(data.hashed_seed(0, step))
        ids.append(T.peek_randint(1000))
        assert int(torch.randint(0, 1000, (1,))) == ids[-1]                     # peeking did not use up the draw
    assert ids == [302, 35, 424], ids


@test
def learning_rate():
    for lr in (2e-5, 1e-4):
        for u, factor in ((1, 0.01), (50, 0.5), (99, 0.99), (100, 1.0), (101, 1.0), (7496, 1.0)):
            assert math.isclose(T.lr_of_update(u, lr, 100), factor * lr, rel_tol=1e-12)


@test
def ema():
    g = T.ema_gamma(0.1)
    assert abs(g - 6.937204) < 1e-6 and abs(g ** 3 + 7 * g ** 2 + (16 - 100) * g + (12 - 100)) < 1e-9
    assert T.ema_beta(1, g) == 0.0 and math.isclose(T.ema_beta(2, g), 0.5 ** (g + 1))
    params, e = [torch.tensor([4.0])], [torch.tensor([10.0])]
    expected = 10.0
    for u, w in ((1, 4.0), (2, 1.0), (3, 7.0)):                               # the weights after updates 1, 2, 3
        params[0].fill_(w)
        b = T.ema_beta(u, g)
        T.ema_update(e, params, b)
        expected = b * expected + (1 - b) * w
        assert math.isclose(float(e[0]), expected, rel_tol=1e-6)
    weights = torch.zeros(1001, dtype=torch.float64)                            # the EMA as a weighted average
    for u in range(1, 1001):
        b = T.ema_beta(u, g)
        weights *= b
        weights[u] += 1 - b
    power = torch.arange(1001, dtype=torch.float64) ** g
    assert abs(float(weights.sum()) - 1) < 1e-12 and float((weights - power / power.sum()).abs().max()) < 1e-5


@test
def clipping():
    g = torch.Generator().manual_seed(0)
    a = [torch.nn.Parameter(torch.zeros(s)) for s in ((7, 3), (11,), (5, 4))]
    b = [torch.nn.Parameter(torch.zeros(s)) for s in ((7, 3), (11,), (5, 4))]
    for x, y in zip(a, b):
        x.grad = torch.randn(x.shape, generator=g)
        y.grad = x.grad.clone()
    norm = torch.nn.utils.clip_grad_norm_(a, 0.1)
    total = torch.nn.utils.get_total_norm([y.grad for y in b])
    torch.nn.utils.clip_grads_with_norm_(b, 0.1, total)
    assert torch.equal(norm, total) and all(torch.equal(x.grad, y.grad) for x, y in zip(a, b))


@test
def validation_items():
    assert data.evenly_spaced(100, 8) == [0, 12, 25, 38, 50, 62, 75, 88]
    assert data.evenly_spaced(100, 32) == [0, 3, 6, 9, 12, 16, 19, 22, 25, 28, 31, 34, 38, 41, 44, 47, 50, 53, 56, 59,
                                           62, 66, 69, 72, 75, 78, 81, 84, 88, 91, 94, 97]
    vs = flow_matching.ValidationSet(None, [], [100])
    like = torch.zeros((1, 48, 31, 30, 52), dtype=torch.bfloat16)               # latents of 121 frames at 832 x 480
    noise = vs.noise(0, 100, like)
    assert flow_matching.tensor_sha(noise) == "71d6d05f86b290d5"                 # noise_sha of this item in the run
    assert not torch.equal(noise, vs.noise(1, 100, like)) and not torch.equal(noise, vs.noise(0, 350, like))


@test
def lora_layers():
    torch.manual_seed(0)
    make = lambda: torch.nn.ModuleDict({"q": torch.nn.Linear(6, 5), "k": torch.nn.Linear(6, 5),
                                        "ffn": torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.GELU(), torch.nn.Linear(8, 6))})
    base = make()
    base_weights = {k: v.clone() for k, v in base.state_dict().items()}
    x = torch.randn(3, 6)
    ref = base["q"](x).detach().clone()
    layers = W.add_lora(base, 4)
    assert sorted(layers) == ["ffn.0", "ffn.2", "k", "q"] and torch.equal(base["q"](x), ref)     # B = 0: unchanged
    with torch.no_grad():
        for m in layers.values():
            m.lora_B.normal_()
    out = base["q"](x).detach().clone()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lora.safetensors")
        W.save_lora(layers, path)
        other = make()
        other.load_state_dict(base_weights)                                     # same base weights, new LoRA layers
        layers2 = W.add_lora(other, 4)
        W.load_lora(layers2, path)
    assert torch.equal(other["q"](x), out) and not torch.equal(out, ref)
    W.set_lora(layers2, False)
    assert torch.equal(other["q"](x), ref)


@test
def epoch_rule():
    def items(loss_of_clip):
        return [{"clip": c, "timestep_id": t, "loss": loss_of_clip[c] * (1 + 0.1 * t), "inputs_sha": c, "noise_sha": f"{c}{t}"}
                for c in loss_of_clip for t in (0, 1)]
    old = items({"a": 1.00, "b": 1.10, "c": 0.90, "d": 1.05})
    cases = (({"a": 0.95, "b": 1.04, "c": 0.86, "d": 0.99}, True),             # about 5 % lower in every clip
             ({"a": 0.995, "b": 1.095, "c": 0.895, "d": 1.045}, False),         # lower in every clip, but by less than 1 %
             ({"a": 0.70, "b": 1.20, "c": 0.60, "d": 1.15}, False))             # 9 % lower on average, but not consistent
    for new, expected in cases:
        e_new, e_old = (sum(x["loss"] for x in i) / len(i) for i in (items(new), old))
        d, se = V.paired_difference(items(new), old)
        assert V.another_epoch(e_new, e_old, d, se) == expected, (new, d, se)


@test
def checkpoint_file():
    params = [torch.nn.Parameter(torch.randn(4, 3)), torch.nn.Parameter(torch.zeros(5, 4))]
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.001)
    sum((p ** 2).sum() for p in params).backward()
    opt.step()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt.pt")
        T.save_checkpoint(path, 3, 3, 0, {"lr": 1e-4, "betas": [0.9, 0.999], "val_timestep_ids": [100, 350]},
                          ["q"], params, [p.detach().clone() for p in params], opt)
        ck = T.load_checkpoint(path)                                            # weights_only=True
        assert ck["step"] == 3 and ck["names"] == ["q"] and torch.equal(ck["params"][0], params[0].detach())
        opt2 = torch.optim.AdamW(params, lr=1e-4)
        opt2.load_state_dict(ck["optimizer"])
        assert torch.equal(opt2.state_dict()["state"][0]["exp_avg"], opt.state_dict()["state"][0]["exp_avg"])
        torch.save({"step": 3, "args": __import__("argparse").Namespace(lr=1e-4)}, path)   # another object type
        try:
            T.load_checkpoint(path)
            raise AssertionError("a checkpoint with an argparse.Namespace was accepted")
        except __import__("pickle").UnpicklingError:
            pass


@test
def lora_files_and_resume_repair():
    torch.manual_seed(1)
    model = torch.nn.ModuleDict({"q": torch.nn.Linear(6, 5), "ffn": torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.GELU(), torch.nn.Linear(8, 6))})
    layers = W.add_lora(model, 4)
    params = [p for m in layers.values() for p in (m.lora_A, m.lora_B)]
    with torch.no_grad():
        for m in layers.values():
            m.lora_B.normal_()
    ema = [p.detach() * 0.5 for p in params]
    with tempfile.TemporaryDirectory() as d:
        W.save_lora(layers, os.path.join(d, "reference.safetensors"))
        paths = T.lora_paths(d, 10)
        for field, path in paths.items():
            T.write_lora_file(path, list(layers), params if field == "params" else ema)
        read = lambda p: open(p, "rb").read()
        assert read(paths["params"]) == read(os.path.join(d, "reference.safetensors"))   # same bytes as save_lora
        before = read(paths["ema"])
        os.remove(paths["ema"])                                                   # a removed export
        ck = {"step": 10, "names": list(layers), "params": [p.detach() for p in params], "ema": ema}
        T.complete_final_files(d, ck)
        assert read(paths["ema"]) == before and not any(f.endswith(".tmp") for f in os.listdir(d))


@test
def video_reuse_rule():
    import generate_videos as G
    with tempfile.TemporaryDirectory() as d:
        video, record = os.path.join(d, "x_wan.mp4"), os.path.join(d, "x_wan.json")
        expected = {"lora_sha256": None, "prompt_sha256": "p", "first_frame_sha256": "f", **G.SAMPLING}
        assert G.existing(video, record, expected) == "new"
        open(video, "wb").write(b"video bytes")
        assert G.existing(video, record, expected) == "video or record missing"
        json.dump({**expected, "video_sha256": flow_matching.file_sha256(video)}, open(record, "w"))
        assert G.existing(video, record, expected) == "same"
        assert G.existing(video, record, {**expected, "lora_sha256": "abc"}).startswith("record differs")
        open(video, "wb").write(b"other bytes")
        assert G.existing(video, record, expected) == "video file differs from its record"


@test
def log_truncation():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "log.jsonl")
        with open(path, "w") as f:
            f.write("".join(json.dumps({"step": s}) + "\n" for s in range(1, 6)) + '{"step": 6, "lo')
        T.truncate_log(path, 3)
        assert [json.loads(l)["step"] for l in open(path)] == [1, 2, 3]


failed = 0
for fn in TESTS:
    try:
        fn()
        print(f"PASS {fn.__name__}")
    except Exception:
        failed += 1
        print(f"FAIL {fn.__name__}\n{traceback.format_exc()}")
print(f"{len(TESTS) - failed} of {len(TESTS)} tests passed")
sys.exit(1 if failed else 0)
