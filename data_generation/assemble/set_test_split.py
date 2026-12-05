"""Set split = "test" for the ALOHA human clips of episodes 0-9 (teammate's baseline inputs); everything else unchanged."""
import json, os, shutil, sys
R = os.path.expanduser("~/sim_video/data/train_v1")
src = f"{R}/manifest_aloha.jsonl"
bak = f"{R}/manifest_aloha.jsonl.bak_before_test_split_2026-11-19"
assert not os.path.exists(bak), "backup exists already"
shutil.copy2(src, bak)
out, changed = [], []
for raw in open(src, encoding="utf-8"):
    l = json.loads(raw)
    if json.dumps(l, ensure_ascii=False) + "\n" != raw and json.dumps(l) + "\n" != raw:
        sys.exit("re-serialisation differs from the file; stop")
    ea = json.dumps(l) + "\n" == raw
    if l["source"] == "aloha_human" and 0 <= l["episode_index"] <= 9:
        assert l["split"] == "train"
        l["split"] = "test"
        changed.append(l["id"])
    out.append(json.dumps(l, ensure_ascii=ea) + "\n")
tmp = src + ".tmp"
open(tmp, "w", encoding="utf-8").writelines(out)
os.replace(tmp, src)
print(len(changed), "clips set to test:", changed)
