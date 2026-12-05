"""Side-by-side videos (simulation | Wan2.2) of every test video on which the two graders disagreed in round 1.

Output: disagreement_videos/
  NN_adjudicated_<id>.mp4  videos with at least one decision still open after round 2 (decided from frames)
  NN_round2_<id>.mp4       videos whose disagreements were all settled in round 2
  index.csv                one row per disputed decision: both graders' answers in both rounds, final, reasons
Each video shows a time stamp and, in a band below, every disputed check with the answers of both rounds.
"""
import csv, os, subprocess, tempfile

G = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(G, "disagreement_videos")
FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
CHECKS = ["count", "force", "shape", "contact", "task"]
PF = {"1": "pass", "0": "fail"}

rd = lambda f: list(csv.DictReader(open(os.path.join(G, f))))
videos = {r["id"]: r for r in rd("videos.csv")}
order = list(videos)
dis, r2a, r2b = rd("disagreements.csv"), rd("round2_gpt.csv"), rd("round2_claude.csv")
adj = {(x["id"], x["check"]): x for x in rd("adjudication.csv")}
cons = {r["id"]: r for r in rd("consensus.csv")}

items = {}  # id -> list of per-check dicts
for x, ya, yb in zip(dis, r2a, r2b):
    assert (ya["id"], ya["check"]) == (yb["id"], yb["check"]) == (x["id"], x["check"])
    k = (x["id"], x["check"])
    by = "adjudicated" if k in adj else "round 2"
    assert (ya["decision"].strip() == yb["decision"].strip()) == (by == "round 2")
    final = cons[x["id"]][x["check"]].strip()
    items.setdefault(x["id"], []).append(dict(
        check=x["check"], gpt_r1=x["gpt"], claude_r1=x["claude"], gpt_r2=ya["decision"].strip(),
        claude_r2=yb["decision"].strip(), final=final, decided_by=by,
        adjudication_reason=adj[k]["reason"] if k in adj else "", gpt_r2_reason=ya["reason"],
        claude_r2_reason=yb["reason"]))

ids = sorted(items, key=lambda i: (all(d["decided_by"] == "round 2" for d in items[i]), order.index(i)))
os.makedirs(OUT, exist_ok=True)
index = []
with tempfile.TemporaryDirectory() as tmp:
    for n, i in enumerate(ids, 1):
        kind = "round2" if all(d["decided_by"] == "round 2" for d in items[i]) else "adjudicated"
        name = f"{n:02d}_{kind}_{i}.mp4"
        lines = [f"{d['check']:8s} round 1: GPT {PF[d['gpt_r1']]}, Claude {PF[d['claude_r1']]}   |   "
                 f"round 2: GPT {PF[d['gpt_r2']]}, Claude {PF[d['claude_r2']]}   |   "
                 f"final: {PF[d['final']].upper()} ({d['decided_by']})" for d in items[i]]
        band = os.path.join(tmp, f"band{n}.txt"); open(band, "w").write("\n".join(lines))
        clock = os.path.join(tmp, "clock.txt"); open(clock, "w").write("t = %{eif:n/24:d}.%{eif:mod(n,24)*100/24:d:2} s")
        bh = 20 + 38 * len(lines)
        fg = (f"[0:v][1:v]hstack=inputs=2,pad=iw:ih+{bh}:0:0:black,"
              f"drawtext=fontfile={BOLD}:text='simulation':x=12:y=10:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6,"
              f"drawtext=fontfile={BOLD}:text='Wan2.2-TI2V-5B':x=844:y=10:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6,"
              f"drawtext=fontfile={BOLD}:textfile={clock}:x=w-tw-12:y=10:fontsize=26:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=6,"
              f"drawtext=fontfile={FONT}:textfile={band}:x=12:y=488:fontsize=21:fontcolor=white:line_spacing=9")
        v = videos[i]
        subprocess.run(["nice", "-n", "10", "ffmpeg", "-y", "-loglevel", "error",
                        "-i", os.path.join(G, v["sim_mp4"]), "-i", os.path.join(G, v["wan_mp4"]),
                        "-filter_complex", fg, "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", os.path.join(OUT, name)], check=True)
        for d in items[i]:
            index.append(dict(file=name, id=i, **d))
        print(name)

with open(os.path.join(OUT, "index.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(index[0]))
    w.writeheader(); w.writerows(index)
print(len(ids), "videos,", len(index), "disputed decisions")
