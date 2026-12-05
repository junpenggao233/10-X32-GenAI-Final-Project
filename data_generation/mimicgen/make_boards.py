"""Review boards: several clips per PNG, each clip one row of 5 frames (0, 40, 80, 100, 120) cropped around the
objects and joint bodies that the text talks about, with the clip id and its action text printed above the row.

The crop box is the union of (a) the pixel tracks of the free objects that are in view and (b) the pixels of the
bodies moved by the non-robot joints (drawer, lid, switch) at frames 0 and 120, plus a 70 px margin, widened to the
video aspect ratio (832:480) and at least 416 x 240 px. Frames are decoded from the MP4 (what training sees).

Usage: python make_boards.py --manifest M.jsonl --ids ids.txt --out DIR [--rows 4] [--prefix NAME]
"""
import argparse
import json
import os
import sys
import textwrap

import h5py
import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simclip"))
import simclip  # noqa: E402

ROOT = os.path.expanduser("~/sim_video/data/train_v1")
DATA = os.path.expanduser("~/sim_video/data/mimicgen")
FRAMES = (0, 40, 80, 100, 120)
CELL_W, CELL_H, TEXT_H = 250, 144, 46
W, H = 832, 480


def joint_body_pixels(line, meta):
    """Pixels of the bodies moved by the non-robot joints at the first and last frame."""
    arts = meta["facts"]["articulations"]
    if not arts:
        return []
    with h5py.File(os.path.join(DATA, line["hdf5"]), "r") as f:
        xml = f["data"][line["demo"]].attrs["model_file"]
        states = f["data"][line["demo"]]["states"][:]
    model = simclip.load_model(xml)
    data = mujoco.MjData(model)
    qpos = states[:, 1:1 + model.nq]
    quats = simclip.quaternion_slices(model)
    out = []
    for k in (0, -1):
        s = float(meta["frames"]["source_index"][k])
        data.qpos[:] = simclip.qpos_at(qpos, s / 20.0, 20.0, quats)
        mujoco.mj_forward(model, data)
        for a in arts.values():
            p = data.xpos[model.body(a["body"]).id]
            u, v, d = simclip.project_depth(p, meta["camera"])
            if d > 0 and np.isfinite(u):
                out.append((u, v))
    return out


def crop_box(line, meta, late=False):
    """late=True: only object positions from frame 96 on, smaller margin and minimum size (endpoint zoom)."""
    pts = []
    k0 = 96 if late else 0
    for o in meta["objects"].values():
        if any(o["in_view"]):
            pts += [p for k, (p, iv) in enumerate(zip(o["pixel"], o["in_view"])) if p is not None and iv and k >= k0]
    if not late:
        pts += joint_body_pixels(line, meta)
    pts = np.array(pts) if pts else np.array([[W / 2, H / 2]])
    m, (mw, mh) = (45, (280, 161)) if late else (70, (416, 240))
    x0, y0 = pts.min(0) - m
    x1, y1 = pts.max(0) + m
    w, h = max(x1 - x0, mw), max(y1 - y0, mh)
    if w / h > W / H:
        h = w * H / W
    else:
        w = h * W / H
    w, h = min(w, W), min(h, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = int(np.clip(cx - w / 2, 0, W - w))
    y0 = int(np.clip(cy - h / 2, 0, H - h))
    return x0, y0, int(x0 + w), int(y0 + h)


def row_image(line, frames=FRAMES, late=False):
    video = os.path.join(ROOT, line["video"])
    with open(os.path.splitext(video)[0] + ".json") as fh:
        meta = json.load(fh)
    box = crop_box(line, meta)
    late_box = crop_box(line, meta, late=True) if late else None
    reader = imageio.get_reader(video)
    try:
        cells = [Image.fromarray(reader.get_data(k)).crop(late_box if (late and k >= 96) else box)
                 .resize((CELL_W, CELL_H)) for k in frames]
    finally:
        reader.close()
    img = Image.new("RGB", (CELL_W * len(frames), CELL_H + TEXT_H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    wrapped = textwrap.wrap(f"[{line['id']}] {line['action_text']}", 205)
    for i, t in enumerate(wrapped[:3]):
        d.text((4, 2 + 14 * i), t, fill=(0, 0, 0))
    for i, (c, k) in enumerate(zip(cells, frames)):
        img.paste(c, (i * CELL_W, TEXT_H))
        tag = " zoom" if (late and k >= 96) else ""
        d.text((i * CELL_W + 4, TEXT_H + 3), f"f{k} {k / 24:.2f}s{tag}", fill=(255, 255, 0))
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ids", required=True, help="text file, one clip id per line (board order)")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--prefix", default="board")
    p.add_argument("--frames", default=",".join(map(str, FRAMES)), help="comma-separated frame indices")
    p.add_argument("--late", action="store_true", help="frames >= 96 cropped tightly around the end positions")
    a = p.parse_args()
    frames = [int(f) for f in a.frames.split(",")]
    with open(os.path.expanduser(a.manifest)) as fh:
        lines = {d["id"]: d for d in (json.loads(l) for l in fh if l.strip())}
    with open(a.ids) as fh:
        ids = [i.strip() for i in fh if i.strip()]
    os.makedirs(a.out, exist_ok=True)
    index = {}
    for b in range(0, len(ids), a.rows):
        rows = [row_image(lines[i], frames, a.late) for i in ids[b:b + a.rows]]
        board = Image.new("RGB", (rows[0].width, sum(r.height for r in rows) + 4 * (len(rows) - 1)), (90, 90, 90))
        y = 0
        for r in rows:
            board.paste(r, (0, y))
            y += r.height + 4
        name = f"{a.prefix}_{b // a.rows:03d}.png"
        board.save(os.path.join(a.out, name))
        index[name] = ids[b:b + a.rows]
    with open(os.path.join(a.out, f"{a.prefix}_index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    print(f"{len(index)} boards, {len(ids)} clips -> {a.out}")


if __name__ == "__main__":
    main()
