# Baseline videos

`wan_batch.py` generates one video per row of `<data>/<camera>/metadata.csv` with Wan2.2-TI2V-5B (DiffSynth-Studio
pipeline) from the first frame of the simulated clip and its prompt: 50 steps, guidance 5, seed 0, 832 x 480,
121 frames, bfloat16, tiled VAE. These are the videos of the "Baseline" row of Table 1. The model folder is
`$WAN_MODEL_DIR` (default `~/sim_video/models/Wan-AI/Wan2.2-TI2V-5B`).
