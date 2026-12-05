"""Data of the fine-tuning: the clips of one split, the video reader, and the order of the training clips.

A split folder of the dataset release (robot_sim_videos_train, robot_sim_videos_val, robot_sim_videos_test) holds the
clips <id>.mp4 and metadata.csv with the columns video (file name) and prompt. Every clip has 121 frames of 832 x 480
pixels at 24 frames per second. The trainer uses all frames as they are: no resizing, cropping or frame skipping.

Order of the training clips. Let N be the number of training clips. Epoch e = 1, 2, ... consists of the training
steps (e - 1) N + 1, ..., e N, and step i uses entry (i - 1) mod N of the permutation of epoch e. The permutation of
epoch 1 comes from a torch.Generator seeded with `seed`, that of epoch e >= 2 from a generator seeded with
hashed_seed("order", seed, e). So every clip is used once per epoch, and the clip of a step depends only on
(seed, step).
"""
import csv, hashlib, os

import torch
from PIL import Image

DATA = os.path.expanduser("~/sim_video/data/train_v1/split_v2/release/staging")
SEED_TEXT = "track_b"          # first part of the text that hashed_seed hashes; another text gives other random draws


def hashed_seed(*parts):
    """A seed in 0 .. 2^63 - 1: the first 8 bytes of the sha256 of the text "track_b:<part 1>:<part 2>:...", read as a
    little-endian integer, with the highest bit cleared."""
    text = ":".join([SEED_TEXT, *map(str, parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") & (2 ** 63 - 1)


def read_split(split_dir):
    """The rows of <split_dir>/metadata.csv, each as a dict with id (file name without .mp4), path and prompt."""
    with open(os.path.join(split_dir, "metadata.csv"), newline="") as f:
        rows = [{"id": os.path.splitext(r["video"])[0], "path": os.path.join(split_dir, r["video"]), "prompt": r["prompt"]}
                for r in csv.DictReader(f)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{split_dir}: two rows have the same clip name")
    return rows


def load_clip(path, frames=121, height=480, width=832):
    """All frames of a clip as PIL RGB images, read the way DiffSynth's video loader reads them (imageio reader,
    get_data(i), Image.fromarray). The clip must already have the given number of frames and size."""
    import imageio
    reader = imageio.get_reader(path, input_params=["-threads", "4"])
    try:
        n = reader.count_frames()
        if n != frames:
            raise ValueError(f"{path}: {n} frames, expected {frames}")
        video = [Image.fromarray(reader.get_data(i)) for i in range(n)]
    finally:
        reader.close()
    if any(im.size != (width, height) or im.mode != "RGB" for im in video):
        raise ValueError(f"{path}: the frames are not RGB images of {width} x {height}")
    return video


def epoch_permutation(n, seed, epoch):
    """The order of the n training clips in epoch `epoch` (1, 2, ...): a permutation of 0, ..., n - 1."""
    s = seed if epoch == 1 else hashed_seed("order", seed, epoch)
    return torch.randperm(n, generator=torch.Generator().manual_seed(s)).tolist()


class ClipOrder:
    """order(step) = (epoch, index of the training clip) for a training step 1, 2, ...; see the text at the top."""

    def __init__(self, n, seed):
        self.n, self.seed, self.permutations = n, seed, {}

    def __call__(self, step):
        epoch, i = (step - 1) // self.n + 1, (step - 1) % self.n
        if epoch not in self.permutations:
            self.permutations[epoch] = epoch_permutation(self.n, self.seed, epoch)
        return epoch, self.permutations[epoch][i]


def evenly_spaced(n_rows, n_pick):
    """Indices of n_pick rows spread evenly over n_rows rows: round(k n_rows / n_pick) for k = 0, ..., n_pick - 1."""
    return [round(k * n_rows / n_pick) for k in range(n_pick)]
