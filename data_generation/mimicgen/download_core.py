"""Download MimicGen core files anonymously into ~/sim_video/data/mimicgen/core/.

Usage: HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python download_core.py coffee_d0 threading_d0 ...
"""
import os
import sys
import time

from huggingface_hub import hf_hub_download

for name in sys.argv[1:]:
    t0 = time.time()
    path = hf_hub_download("amandlek/mimicgen_datasets", f"core/{name}.hdf5", repo_type="dataset",
                           local_dir=os.path.expanduser("~/sim_video/data/mimicgen"), token=False)
    print(f"done {name} {os.path.getsize(path) / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
print("ALL DONE", flush=True)
