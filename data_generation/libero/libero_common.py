"""Helpers for the LIBERO part of the video dataset.

LIBERO HDF5 (yifengzhu-hf/LIBERO-datasets): one file per task, data.attrs has env_args (control_freq), problem_info
(language_instruction) and bddl_file_name; each data/demo_k has `states` (T x (1 + nq + nv), robosuite flattened
MjSimState) and attrs model_file (MJCF with asset paths of the recording machine).
"""
import json
import os
import re
import sys

HOME = os.path.expanduser("~")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simclip"))  # simclip (sidecar schema 2)
import simclip  # noqa: E402

LIBERO_PKG = os.path.join(HOME, "sim_video/third_party/LIBERO-master/libero/libero")
# Recorded paths: /home/<user>/workspace/libero-dev/chiliocosm/assets/... -> <LIBERO package>/assets/...
simclip.ASSET_ROOTS["chiliocosm"] = (LIBERO_PKG, "assets/")
# (robosuite/models/... is mapped by simclip to the installed robosuite package)

TRAIN_ROOT = os.path.join(HOME, "sim_video/data/train_v1")
DATA_ROOT = os.path.join(HOME, "sim_video/data/libero")


def task_info(h5):
    """(language_instruction, control_hz, bddl_file_name) of an opened LIBERO HDF5 file."""
    a = h5["data"].attrs
    instr = json.loads(a["problem_info"])["language_instruction"]
    hz = simclip.control_hz_from_env_args(a["env_args"])
    return instr, hz, str(a["bddl_file_name"])


def scene_family(task_file):
    """'KITCHEN_SCENE5' from 'KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet_demo.hdf5'; for the suites
    without a scene prefix (libero_goal/object/spatial) returns None."""
    m = re.match(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", os.path.basename(task_file))
    return m.group(1) if m else None


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return re.sub(r"_+", "_", s)


def demo_keys(h5):
    return sorted(h5["data"].keys(), key=lambda k: int(k.split("_")[1]))
