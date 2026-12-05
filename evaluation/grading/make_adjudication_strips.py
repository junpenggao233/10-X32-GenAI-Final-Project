"""One image per still-open decision: generated frames at t = 0 and at every time both graders' round-2 reasons
cite (max 6 frames), plus the simulation's final frame for 'task'."""
import csv, os, re, subprocess
import numpy as np
from PIL import Image, ImageDraw
G = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: list(csv.DictReader(open(os.path.join(G, f))))
vids = {r["id"]: r for r in rd("videos.csv")}
dis, ra, rb = rd("disagreements.csv"), rd("round2_gpt.csv"), rd("round2_claude.csv")
def read(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 480, 832, 3)
cache, k = {}, 0
for x, a, b in zip(dis, ra, rb):
    if a["decision"].strip() == b["decision"].strip():
        continue
    k += 1
    ts = {0.0}
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*s\b", a["reason"] + " " + b["reason"]):
        t0 = float(m.group(1)); t1 = float(m.group(2)) if m.group(2) else t0
        ts |= {t0, t1, round((t0 + t1) / 2 * 8) / 8}
    ts = sorted(t for t in ts if 0 <= t <= 5)
    if len(ts) > 6:
        ts = [ts[0]] + [ts[i] for i in np.linspace(1, len(ts) - 1, 5).round().astype(int)]
    v = vids[x["id"]]
    if v["wan_mp4"] not in cache:
        cache[v["wan_mp4"]] = read(os.path.join(G, v["wan_mp4"]))
    wan = cache[v["wan_mp4"]]
    cells = [(f"GENERATED t={t:.2f} s", wan[min(120, round(t * 24))]) for t in ts]
    if x["check"] == "task":
        cells.append(("SIMULATION final (reference)", read(os.path.join(G, v["sim_mp4"]))[-1]))
    CW, CH = 560, 323
    cols = 3; rows = (len(cells) + cols - 1) // cols
    W = Image.new("RGB", (CW * cols, (CH + 20) * rows + 40), "white"); d = ImageDraw.Draw(W)
    d.text((6, 4), f"[{k}] {x['id']}  check={x['check']}", fill="blue")
    d.text((6, 20), f"prompt: {v['prompt'][-180:]}", fill="black")
    for j, (lab, f) in enumerate(cells):
        X, Y = (j % cols) * CW, 40 + (j // cols) * (CH + 20)
        W.paste(Image.fromarray(f).resize((CW, CH)), (X, Y + 20))
        d.text((X + 4, Y + 4), lab, fill="red" if "SIM" in lab else "black")
    W.save(os.path.join(G, "adjudication_strips", f"{k:02d}_{x['check']}_{x['id'][:60]}.jpg"), quality=88)
print(k, "strips")
