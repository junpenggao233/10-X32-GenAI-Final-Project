"""Download whole LIBERO task files anonymously from Hugging Face into ~/sim_video/data/libero/hdf5/<suite>/.

Usage: HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python download_files.py libero_90/X_demo.hdf5 ...
"""
import os
import sys
import time

from huggingface_hub import hf_hub_download

import libero_common as lc

REPO = "yifengzhu-hf/LIBERO-datasets"

for path in sys.argv[1:]:
    t0 = time.time()
    out = hf_hub_download(REPO, path, repo_type="dataset", token=False, local_dir=os.path.join(lc.DATA_ROOT, "hdf5"))
    print(f"{path}: {os.path.getsize(out) / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)
