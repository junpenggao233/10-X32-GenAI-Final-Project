"""Fixed validation loss of saved LoRA files, a table that compares them, and the rule for running another epoch.

Compute (GPU): for every file in --lora ("none" = the frozen model, LoRA layers switched off) the fixed validation loss
on --val_clips validation clips (evenly spaced in the split) x the time-step indices --val_timestep_ids, with the code
and the item rules of the trainer's validation (with --val_clips 8 the items are exactly the trainer's). One JSON file
per LoRA file in --out (frozen.json for "none"). Then the table below is printed.

Compare (CPU): with --compare, the same table from JSON files written before.

Table: one row per file, in the given order: the mean loss e over all items and, for every file after the first, the
paired difference to the file before it: d_c = (mean loss of clip c, this file) - (the same, file before), their mean
d over the clips and its standard error. The last column applies the rule for another epoch (another_epoch).

    python validate_lora.py --out RUN/epoch_eval --lora none RUN/lora_ema_it3748.safetensors RUN/lora_ema_it7496.safetensors
    python validate_lora.py --compare RUN/epoch_eval/frozen.json RUN/epoch_eval/lora_ema_it3748.json RUN/epoch_eval/lora_ema_it7496.json
"""
import argparse, json, math, os

import data


def per_clip_means(items):
    """{clip: mean loss over the clip's items}; the time steps of one clip share its latents, so the clip is the unit."""
    clips = {}
    for x in items:
        clips.setdefault(x["clip"], []).append(x["loss"])
    return {c: sum(v) / len(v) for c, v in clips.items()}


def paired_difference(new_items, old_items):
    """Mean d and standard error of d_c = (clip mean, new) - (clip mean, old) over the clips. Both lists must hold the
    same items (same clip, time step, inputs and noise)."""
    key = lambda x: (x["clip"], x["timestep_id"], x["inputs_sha"], x["noise_sha"])
    if sorted(map(key, new_items)) != sorted(map(key, old_items)):
        raise ValueError("the two evaluations do not have the same validation items")
    new, old = per_clip_means(new_items), per_clip_means(old_items)
    d = [new[c] - old[c] for c in new]
    mean = sum(d) / len(d)
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else float("nan")
    return mean, se


def another_epoch(e_new, e_old, d, se, min_decrease=0.01, n_se=2.0):
    """Rule for another epoch: the validation loss of the epoch end fell, against the epoch end before (for epoch 1:
    against the frozen model), by at least 1 % AND the paired difference is below -2 standard errors."""
    return e_new <= (1 - min_decrease) * e_old and d < -n_se * se


def print_table(reports):
    print(f"{'file':<28} {'mean loss e':>12} {'d (to the row above)':>21} {'standard error':>15} {'e change':>9}  another epoch")
    for i, (name, r) in enumerate(reports):
        e = sum(x["loss"] for x in r["items"]) / len(r["items"])
        if i == 0:
            print(f"{name:<28} {e:12.6f}")
            continue
        prev = reports[i - 1][1]
        e_old = sum(x["loss"] for x in prev["items"]) / len(prev["items"])
        d, se = paired_difference(r["items"], prev["items"])
        rule = "yes" if another_epoch(e, e_old, d, se) else "no"
        print(f"{name:<28} {e:12.6f} {d:+21.6f} {se:15.6f} {100 * (e / e_old - 1):+8.2f}%  {rule}")


def compute(a):
    import torch
    import flow_matching as F
    import wan_common as W
    torch.set_num_threads(a.threads)
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    val_all = data.read_split(os.path.join(a.data, "robot_sim_videos_val"))
    rows_idx = data.evenly_spaced(len(val_all), a.val_clips)
    rows = [val_all[i] for i in rows_idx]
    files = [None if f == "none" else os.path.abspath(os.path.expanduser(f)) for f in a.lora]
    names = ["frozen" if f is None else os.path.basename(f).replace(".safetensors", "") for f in files]
    if len(set(names)) != len(names):
        raise SystemExit("two LoRA files have the same file name")
    W.wait_for_resources(a.min_gpu_free_mb, a.min_ram_avail_gb)
    pipe, layers, module, recorder = F.load_model(a.rank, a.seed)
    validation = F.ValidationSet(module, rows, a.val_timestep_ids, a.val_seed, a.frames, a.height, a.width)
    reports = []
    for f, name in zip(files, names):
        if f is None:
            W.set_lora(layers, False)
        else:
            W.load_lora(layers, f)                 # refuses files with other layers, other keys or non-finite values
            W.set_lora(layers, True)
        items = validation.evaluate()
        r = {"lora_file": f, "lora_sha256": None if f is None else F.file_sha256(f), "clips": [row["id"] for row in rows],
             "rows": rows_idx, "timestep_ids": a.val_timestep_ids, "val_seed": a.val_seed, **F.summarize(items),
             "per_clip_mean_loss": per_clip_means(items), "items": items}
        with open(os.path.join(out, name + ".json"), "w") as fh:
            json.dump(r, fh, indent=1)
        print(f"{name}: mean loss {r['loss']:.6f} over {len(items)} items", flush=True)
        if not math.isfinite(r["loss"]):
            raise SystemExit(f"{name}: the validation loss is not finite")
        reports.append((name, r))
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora", nargs="+", help='LoRA files in the order of the table; "none" = the frozen model')
    p.add_argument("--out", help="folder for the JSON files")
    p.add_argument("--compare", nargs="+", help="JSON files written before (no GPU)")
    p.add_argument("--data", default=data.DATA)
    p.add_argument("--val_clips", type=int, default=32)
    p.add_argument("--val_timestep_ids", type=int, nargs="+", default=[100, 350, 600, 850, 950])
    p.add_argument("--val_seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="seed of the LoRA matrices A before a file is loaded (as the trainer)")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--frames", type=int, default=121)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--min_gpu_free_mb", type=float, default=40000)
    p.add_argument("--min_ram_avail_gb", type=float, default=40)
    a = p.parse_args()
    if a.compare:
        reports = [(os.path.basename(f).replace(".json", ""), json.load(open(f))) for f in a.compare]
    elif a.lora and a.out:
        reports = compute(a)
    else:
        p.error("give --lora and --out, or --compare")
    print_table(reports)


if __name__ == "__main__":
    main()
