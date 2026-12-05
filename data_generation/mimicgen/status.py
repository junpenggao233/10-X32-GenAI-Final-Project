"""Progress of the full run from parts/worker*.log: accepted / rejected episodes per pool, rejection reasons."""
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
acc, rej, why, kinds, guard, done, fin = (collections.Counter(), collections.Counter(), collections.Counter(),
                                         collections.Counter(), 0, [], 0)
times = []
for path in sorted(glob.glob(os.path.join(HERE, "parts", "worker*.log"))):
    for line in open(path):
        d = json.loads(line)
        if "accepted" in d and "task" in d:
            key = f"{d['task']}_{d['file']}"
            if d["accepted"]:
                acc[key] += 1
                kinds[(key, d["kind"])] += 1
                times.append(d.get("time_total_s", 0))
            else:
                rej[key] += 1
                e = d["error"]
                why[(key, "padding with moving arm" if "padding" in e else "penetration > 10 mm" if "penetration"
                     in e else e[:120])] += 1
        guard += bool(d.get("memory_guard_wait"))
        if "pool_done" in d:
            done.append(d)
        fin += bool(d.get("finished"))
for k in sorted(set(acc) | set(rej)):
    print(f"{k:28s} accepted {acc[k]:4d}  rejected {rej[k]:4d}  "
          f"(main {kinds[(k, 'main')]}, spares {kinds[(k, 'spares')]}, extra {kinds[(k, 'extra')]})")
print("rejections:", dict(why))
print("pools done:", [(d["pool_done"], d["accepted"], d["need"]) for d in done], "workers finished:", fin,
      "guard waits:", guard)
if times:
    print(f"accepted episodes {len(times)}, mean {sum(times) / len(times):.2f} s per episode (2 clips)")
