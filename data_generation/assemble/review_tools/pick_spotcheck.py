"""Pick the spot-check clips: random, stratified, from passing train clips that no review record names directly."""
import json, os, random, collections, sys
R = os.path.expanduser("~/sim_video/data/train_v1")
rep = json.load(open(sys.argv[1]))
status = {e["id"]: e["status"] for e in rep["entries"]}
reviewed = set()
for f in ("reviews.jsonl", "reviews_libero.jsonl", "reviews_mimicgen.jsonl"):
    for raw in open(f"{R}/{f}"):
        r = json.loads(raw)
        reviewed |= set(r["reviewed_clip_ids"]) if r["scope"] == "template" else {r["id"]}
lines = {}
for mf in ("manifest_mimicgen.jsonl", "manifest_libero.jsonl", "manifest_aloha.jsonl"):
    for raw in open(f"{R}/{mf}"):
        l = json.loads(raw)
        lines[l["id"]] = l
pool = [l for l in lines.values() if status[l["id"]] == "pass" and l["split"] == "train" and l["id"] not in reviewed]
rng = random.Random(20261119)
picks = []
# LIBERO: 30 distinct tasks, 15 per camera
lib = collections.defaultdict(list)
for l in pool:
    if l["source"] == "libero": lib[l["task"]].append(l)
tasks = sorted(lib); rng.shuffle(tasks); tasks = tasks[:30]
cams = ["agentview"] * 15 + ["threequarter"] * 15; rng.shuffle(cams)
for t, c in zip(tasks, cams):
    cand = sorted([l for l in lib[t] if l["camera"] == c], key=lambda l: l["id"])
    picks.append(rng.choice(cand))
# MimicGen: every task type, one clip per camera, different episodes
mg = collections.defaultdict(list)
for l in pool:
    if l["source"].startswith("mimicgen"): mg[l["task"]].append(l)
for t in sorted(mg):
    a = rng.choice(sorted([l for l in mg[t] if l["camera"] == "agentview"], key=lambda l: l["id"]))
    b = rng.choice(sorted([l for l in mg[t] if l["camera"] == "threequarter" and l["episode_key"] != a["episode_key"]],
                          key=lambda l: l["id"]))
    picks += [a, b]
# ALOHA scripted: 5 per task, cameras mixed
al = collections.defaultdict(list)
for l in pool:
    if l["source"] == "aloha_scripted": al[l["task"]].append(l)
for t in sorted(al):
    cs = sorted(al[t], key=lambda l: l["id"]); rng.shuffle(cs)
    got, n_cam = [], collections.Counter()
    for l in cs:
        if len(got) == 5: break
        if n_cam[l["camera"]] >= 3 or any(g["episode_key"] == l["episode_key"] for g in got): continue
        got.append(l); n_cam[l["camera"]] += 1
    picks += got
out = [{"id": l["id"], "source": l["source"], "task": l["task"], "camera": l["camera"], "video": l["video"],
        "template_variant": l["template_variant"], "prompt": l["prompt"], "claims": l["claims"],
        "unmeasured": l["unmeasured"]} for l in picks]
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(len(out), collections.Counter((o["source"], o["camera"]) for o in out))
print("pool", len(pool), "reviewed ids", len(reviewed))
