"""Checks of the checkpoint and of the LoRA file of the trainer (train_grpo.py), on a small stand-in for the model.
CPU, needs torch and the packages that train_grpo.py imports:  python tests/test_checkpoint.py

1. A checkpoint is read back with torch.load(weights_only=True): tensors and plain values only.
2. A file that holds another Python object is not loaded (the trainer then falls back to the previous checkpoint).
3. The LoRA file is written under a temporary name and renamed; no temporary file is left.
4. export_due names the groups after which a LoRA file is written.
5. A run that was stopped after the checkpoint of its last group but before the LoRA file: the file can be written
   again from the checkpoint and holds the same weights.
"""
import argparse, os, sys, tempfile
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # the folder of the RL code
import wan_common as W
import train_grpo as T

passed = []


def check(name, ok):
    assert ok, name
    passed.append(name)


torch.manual_seed(0)
layers = {f"blocks.{i}.attn.q": W.LoRALinear(torch.nn.Linear(8, 8), 2) for i in range(3)}
params = [q for m in layers.values() for q in (m.lora_A, m.lora_B)]
with torch.no_grad():
    for q in params:
        q.copy_(torch.randn_like(q))
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
sum((q ** 2).sum() for q in params).backward()
opt.step()
key = {"rank": 2, "lr": 1e-4, "seed": 0, "conditions_sha256": "ab" * 32}
state = {k: v.clone() for k, v in W.lora_state(layers).items()}

with tempfile.TemporaryDirectory(prefix="ckpttest_") as out:
    # 1. the checkpoint is read back with weights_only=True
    T.save_checkpoint(out, 10, layers, opt, key)
    ckpt, name = T.load_checkpoint(out)
    check("the checkpoint is read back", name == "ckpt.pt" and ckpt["it"] == 10 and ckpt["key"] == key)
    check("its LoRA weights are the saved ones", all(torch.equal(ckpt["lora"][k], state[k]) for k in state))
    opt2 = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    opt2.load_state_dict(ckpt["opt"])
    check("the optimizer state loads", len(opt2.state_dict()["state"]) == len(params))

    # 2. a file with another Python object is refused
    T.save_checkpoint(out, 11, layers, opt, key)         # ckpt.pt = group 11, ckpt_prev.pt = group 10
    other = argparse.Namespace(x=1)                      # an object that is neither a tensor nor a plain value
    torch.save({"it": 12, "lora": state, "opt": opt.state_dict(), "key": key, "extra": other}, os.path.join(out, "ckpt.pt"))
    ckpt, name = T.load_checkpoint(out)
    check("a file with a Python object is not loaded; the previous checkpoint is used", name == "ckpt_prev.pt" and ckpt["it"] == 10)

    # 3. the LoRA file
    path = T.export_lora(layers, out, 10)
    check("the LoRA file has its name", path == T.lora_file(out, 10) and os.path.exists(path))
    check("no temporary file is left", not [f for f in os.listdir(out) if f.endswith(".tmp")])
    check("it holds the weights", all(torch.equal(v, state[k]) for k, v in load_file(path).items()))

    # 4. after which groups a LoRA file is written
    due = [k for k in range(0, 51) if T.export_due(k, 10, 50)]
    check("every 10 groups", due == [10, 20, 30, 40, 50])
    check("also after the last group", T.export_due(7, 10, 7) and not T.export_due(0, 10, 7) and not T.export_due(6, 10, 7))

    # 5. the file is missing after a stop: it is written again from the checkpoint
    os.remove(path)
    T.save_checkpoint(out, 10, layers, opt, key)
    ckpt, _ = T.load_checkpoint(out)
    fresh = {n: W.LoRALinear(torch.nn.Linear(8, 8), 2) for n in layers}
    W.load_lora_state(fresh, {n: {"A": ckpt["lora"][f"{n}.lora_A.default.weight"],
                                  "B": ckpt["lora"][f"{n}.lora_B.default.weight"]} for n in fresh})
    start = ckpt["it"]
    if T.export_due(start, 10, 10) and not os.path.exists(T.lora_file(out, start)):
        T.export_lora(fresh, out, start)
    check("the missing LoRA file is written again with the same weights",
          all(torch.equal(v, state[k]) for k, v in load_file(T.lora_file(out, 10)).items()))

print(f"{len(passed)} checks passed")
