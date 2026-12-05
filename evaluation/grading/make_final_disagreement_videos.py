"""Side-by-side videos (simulation | Wan2.2) of the 21 test videos with a decision still open after round 2.

Output: final_disagreements/NN_<id>.mp4 (same order as files 01-21 in disagreement_videos/).
The band below each video shows only the checks still open after round 2: each grader's round-2 answer and
reason, and the final decision with its reason (from adjudication.csv). Reads disagreement_videos/index.csv.
"""
import csv, os, subprocess, tempfile, textwrap

G = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(G, "final_disagreements")
FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
PF = {"1": "pass", "0": "fail"}
videos = {r["id"]: r for r in csv.DictReader(open(os.path.join(G, "videos.csv")))}
rows = [r for r in csv.DictReader(open(os.path.join(G, "disagreement_videos", "index.csv")))
        if r["decided_by"] == "adjudicated"]
by_id = {}
for r in rows:
    by_id.setdefault(r["id"], []).append(r)
ids = sorted(by_id, key=lambda i: by_id[i][0]["file"])  # keeps the 01-21 order
os.makedirs(OUT, exist_ok=True)

wrap = lambda s: textwrap.wrap(s, 150, subsequent_indent="      ")
with tempfile.TemporaryDirectory() as tmp:
    clock = os.path.join(tmp, "clock.txt")
    open(clock, "w").write("t = %{eif:n/24:d}.%{eif:mod(n,24)*100/24:d:2} s")
    for n, i in enumerate(ids, 1):
        lines = []
        for r in by_id[i]:
            lines += [f"[{r['check'].upper()}]"]
            lines += wrap(f"GPT: {PF[r['gpt_r2']]}. {r['gpt_r2_reason']}")
            lines += wrap(f"Claude: {PF[r['claude_r2']]}. {r['claude_r2_reason']}")
            lines += wrap(f"Final: {PF[r['final']].upper()}. {r['adjudication_reason']}")
        band = os.path.join(tmp, f"band{n}.txt")
        open(band, "w").write("\n".join(lines).replace("%", "%%"))
        bh = 20 + 34 * len(lines)
        bh += bh % 2
        fg = (f"[0:v][1:v]hstack=inputs=2,pad=iw:ih+{bh}:0:0:black,"
              f"drawtext=fontfile={BOLD}:text='simulation':x=12:y=10:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6,"
              f"drawtext=fontfile={BOLD}:text='Wan2.2-TI2V-5B':x=844:y=10:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6,"
              f"drawtext=fontfile={BOLD}:textfile={clock}:x=w-tw-12:y=10:fontsize=26:fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=6,"
              f"drawtext=fontfile={FONT}:textfile={band}:x=12:y=490:fontsize=19:fontcolor=white:line_spacing=7")
        name = f"{n:02d}_{i}.mp4"
        v = videos[i]
        subprocess.run(["nice", "-n", "10", "ffmpeg", "-y", "-loglevel", "error",
                        "-i", os.path.join(G, v["sim_mp4"]), "-i", os.path.join(G, v["wan_mp4"]),
                        "-filter_complex", fg, "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", os.path.join(OUT, name)], check=True)
        print(f"{name:95s}", ", ".join(f"{r['check']}: GPT {PF[r['gpt_r2']]} / Claude {PF[r['claude_r2']]} -> {PF[r['final']]}" for r in by_id[i]))
print(len(ids), "videos,", len(rows), "open decisions")
