"""Record of the inputs that produced a generated video, and the rule for reusing an existing video.

generate_videos.py writes, next to each video <id>_wan.mp4, the file <id>_wan.record.json:
  prompt_sha256       SHA-256 of the prompt text (UTF-8)
  first_frame_sha256  SHA-256 of the first-frame image file
  model               name of the model folder
  settings            sampling settings: SHA-256 of the negative prompt, steps, guidance scale (cfg), seed,
                      number of frames, width, height, frame rate (fps), tiled VAE, video quality

Rule (reuse_decision): a video that does not exist is generated; an existing video is reused only if its record
equals the record of the current inputs; an existing video without a record, with an unreadable record or with
another record is a conflict, and the caller stops unless it was asked to generate the video again.
Only the Python standard library is used, so the rule can be tested without the model (tests/test_video_records.py).
"""
import hashlib, json, os


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_path(mp4):
    """<id>_wan.mp4 -> <id>_wan.record.json"""
    return (mp4[:-4] if mp4.endswith(".mp4") else mp4) + ".record.json"


def make_record(prompt, first_frame, model_dir, negative_prompt, **settings):
    """Record of one video's inputs. settings: the sampling settings as keyword arguments (JSON values)."""
    return {"prompt_sha256": sha256_text(prompt),
            "first_frame_sha256": sha256_file(first_frame),
            "model": os.path.basename(os.path.normpath(model_dir)),
            "settings": {"negative_prompt_sha256": sha256_text(negative_prompt), **settings}}


def reuse_decision(mp4, record):
    """("generate", "") if mp4 does not exist, ("reuse", "") if it exists and its record equals `record`,
    else ("conflict", reason)."""
    if not os.path.exists(mp4):
        return "generate", ""
    rp = record_path(mp4)
    if not os.path.exists(rp):
        return "conflict", f"no record {os.path.basename(rp)}"
    try:
        old = json.load(open(rp))
    except (OSError, ValueError) as e:
        return "conflict", f"unreadable record {os.path.basename(rp)} ({e})"
    if not isinstance(old, dict):
        return "conflict", f"unreadable record {os.path.basename(rp)} (not a JSON object)"
    differ = sorted(k for k in set(old) | set(record) if k != "settings" and old.get(k) != record.get(k))
    s_old, s_new = old.get("settings") or {}, record.get("settings") or {}
    if not isinstance(s_old, dict):
        s_old = {}
    differ += sorted(f"settings.{k}" for k in set(s_old) | set(s_new) if s_old.get(k) != s_new.get(k))
    if differ:
        return "conflict", "record differs in " + ", ".join(differ)
    return "reuse", ""


def remove_record(mp4):
    rp = record_path(mp4)
    if os.path.exists(rp):
        os.remove(rp)


def write_record(mp4, record):
    rp = record_path(mp4)
    with open(rp + ".part", "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    os.replace(rp + ".part", rp)
