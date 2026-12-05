"""Frame sheets of one generated video for the graders. Needs numpy, Pillow and ffmpeg (imageio-ffmpeg or the system's).

make_pair_sheet (used for the reward): for each of 11 times at equal spacing from the first to the last frame
    (t = 0, 0.5, ..., 5 s for 121 frames at 24 frames per second) the generated frame and, directly below it, the
    frame of the simulation at the same time. The simulation is the ground truth of the condition.
make_sheet (layout of the midway grading, project/sim_render/test50_grading/make_sheets.py): the 11 generated
    frames, then only the final frame of the simulation.
sim_strip: the 11 simulation frames of a condition as one image, so that the training machine needs no simulated videos."""
import json, subprocess
import numpy as np
from PIL import Image, ImageDraw


def read_frames(path):
    """All frames of a video as uint8 arrays (h, w, 3), and its frame rate."""
    try:
        import imageio_ffmpeg
        gen = imageio_ffmpeg.read_frames(path, pix_fmt="rgb24")
        meta = next(gen)
        w, h = meta["size"]
        return [np.frombuffer(b, np.uint8).reshape(h, w, 3) for b in gen], float(meta["fps"])
    except ImportError:
        info = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
             "-of", "json", path], capture_output=True, text=True, check=True).stdout)["streams"][0]
        w, h = int(info["width"]), int(info["height"])
        num, den = info["r_frame_rate"].split("/")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)), float(num) / float(den)


def make_sheet(gen_mp4, sim_final, out_jpg, cell=(416, 240)):
    """sim_final: an image file with the simulation's final frame, or a video whose last frame is taken."""
    f, fps = read_frames(gen_mp4)
    idx = [round(k * (len(f) - 1) / 10) for k in range(11)]
    if sim_final.lower().endswith((".png", ".jpg", ".jpeg")):
        ref = np.asarray(Image.open(sim_final).convert("RGB"))
    else:
        ref = read_frames(sim_final)[0][-1]
    cells = [(f"GENERATED t={i / fps:.1f} s", f[i]) for i in idx] + [("SIMULATION final frame (reference)", ref)]
    cw, ch = cell
    sheet = Image.new("RGB", (cw * 4, (ch + 18) * 3), "white")
    d = ImageDraw.Draw(sheet)
    for k, (label, frame) in enumerate(cells):
        x, y = (k % 4) * cw, (k // 4) * (ch + 18)
        sheet.paste(Image.fromarray(frame).resize((cw, ch)), (x, y + 18))
        d.text((x + 4, y + 3), label, fill="red" if "SIM" in label else "black")
    sheet.save(out_jpg, quality=88)
    return out_jpg


N_T = 11


def _indices(n):
    return [round(k * (n - 1) / (N_T - 1)) for k in range(N_T)]


def sim_strip(sim_mp4, out_jpg, cell=(416, 240)):
    """The 11 simulation frames (same relative times as on a sheet), side by side, as one JPEG."""
    f, _ = read_frames(sim_mp4)
    cw, ch = cell
    strip = Image.new("RGB", (cw * N_T, ch))
    for k, i in enumerate(_indices(len(f))):
        strip.paste(Image.fromarray(f[i]).resize((cw, ch)), (k * cw, 0))
    strip.save(out_jpg, quality=90)
    return out_jpg


def _sim_cells(sim, cell):
    """The 11 simulation cells from a strip image written by sim_strip, or from a simulated video."""
    cw, ch = cell
    if sim.lower().endswith((".png", ".jpg", ".jpeg")):
        strip = Image.open(sim).convert("RGB")
        assert strip.size == (cw * N_T, ch), f"{sim}: not a strip of {N_T} cells of {cw} x {ch}"
        return [strip.crop((k * cw, 0, (k + 1) * cw, ch)) for k in range(N_T)]
    f, _ = read_frames(sim)
    return [Image.fromarray(f[i]).resize((cw, ch)) for i in _indices(len(f))]


def make_pair_sheet(gen_mp4, sim, out_jpg, cell=(416, 240), duration_s=5.0):
    """Sheet with generated and simulated frames at the same times: 4 times per row, 3 rows; in each cell pair the
    GENERATED frame is on top (black label) and the SIMULATION frame directly below it (red label).
    sim: a strip image written by sim_strip, or the simulated video."""
    f, _ = read_frames(gen_mp4)
    cw, ch = cell
    gen_cells = [Image.fromarray(f[i]).resize((cw, ch)) for i in _indices(len(f))]
    sim_cells = _sim_cells(sim, cell)
    rh = ch + 18
    sheet = Image.new("RGB", (cw * 4, rh * 2 * 3), "white")
    d = ImageDraw.Draw(sheet)
    for k in range(N_T):
        t = duration_s * k / (N_T - 1)
        x, y = (k % 4) * cw, (k // 4) * 2 * rh
        d.text((x + 4, y + 3), f"GENERATED t={t:.1f} s", fill="black")
        sheet.paste(gen_cells[k], (x, y + 18))
        d.text((x + 4, y + rh + 3), f"SIMULATION t={t:.1f} s (ground truth)", fill="red")
        sheet.paste(sim_cells[k], (x, y + rh + 18))
    sheet.save(out_jpg, quality=88)
    return out_jpg
