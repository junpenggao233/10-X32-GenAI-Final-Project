"""Build videos.csv and one frame sheet per test video (50 = 30 new + 20 earlier baseline videos).

Sheet: generated (Wan) frames at t = 0, 0.5, ..., 5 s (11 cells) + the simulation's final frame (reference).
New videos:  new30/<id>.mp4 (simulation), new30/wan/<id>_wan.mp4 (Wan), prompts in new30/metadata.csv.
Old videos:  ../tasks10/<camera>/<name>.mp4 and ../tasks10/<camera>/wan/<name>_wan.mp4, prompts in metadata.csv.
"""
import csv, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

G = os.path.dirname(os.path.abspath(__file__))
T10 = os.path.join(os.path.dirname(G), "tasks10")
FR = list(range(0, 121, 12))
CW, CH = 416, 240


def read(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 480, 832, 3)


rows = []
for r in csv.DictReader(open(os.path.join(G, "new30", "metadata.csv"))):
    i = r["video"][:-4]
    rows.append({"id": i, "group": "new", "prompt": r["prompt"],
                 "sim_mp4": f"new30/{i}.mp4", "wan_mp4": f"new30/wan/{i}_wan.mp4"})
for cam in ("threequarter", "agentview"):
    for r in csv.DictReader(open(os.path.join(T10, cam, "metadata.csv"))):
        n = r["video"][:-4]
        rows.append({"id": f"old_{cam}_{n}", "group": "old", "prompt": r["prompt"],
                     "sim_mp4": f"../tasks10/{cam}/{n}.mp4", "wan_mp4": f"../tasks10/{cam}/wan/{n}_wan.mp4"})
assert len(rows) == 50 and len({r["id"] for r in rows}) == 50

missing = [r["id"] for r in rows if not os.path.isfile(os.path.join(G, r["wan_mp4"]))]
if missing:
    sys.exit(f"{len(missing)} Wan videos missing, e.g. {missing[:3]}")
for r in rows:
    wan, sim = read(os.path.join(G, r["wan_mp4"])), read(os.path.join(G, r["sim_mp4"]))
    assert len(wan) == 121 and len(sim) == 121, r["id"]
    cells = [(f"GENERATED t={i/24:.1f} s", wan[i]) for i in FR] + [("SIMULATION final frame (reference)", sim[-1])]
    W = Image.new("RGB", (CW * 4, (CH + 18) * 3), "white"); d = ImageDraw.Draw(W)
    for k, (lab, f) in enumerate(cells):
        x, y = (k % 4) * CW, (k // 4) * (CH + 18)
        W.paste(Image.fromarray(f).resize((CW, CH)), (x, y + 18))
        d.text((x + 4, y + 3), lab, fill="red" if "SIM" in lab else "black")
    r["sheet"] = f"sheets/{r['id']}.jpg"
    W.save(os.path.join(G, r["sheet"]), quality=88)
with open(os.path.join(G, "videos.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "group", "prompt", "sheet", "wan_mp4", "sim_mp4"])
    w.writeheader(); w.writerows(rows)
print(len(rows), "sheets written")
