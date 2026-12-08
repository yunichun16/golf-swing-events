"""Measure what auto-crop buys when the golfer is small in the frame.

GolfDB has no uncropped videos, so this builds them: each validation clip is
pasted, enlarged, into a 1280x720 frame at a random position over a static
textured background. The model is then run three ways:

  original      the GolfDB clip as distributed (the benchmark setting)
  wide          the 1280x720 video, whole frame squeezed to the model's input
  wide + crop   the 1280x720 video after automatic cropping

    uv run python -m swingseq.crop_eval --clips 60
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import app
from .analyze import ordered_events, probs_full
from .data import EVENT_NAMES, frames_to_tensor, load_annotations, read_video, split_records
from .evaluate import load_checkpoint, pick_device, tolerance

W, H = 1280, 720


def background(rng: np.random.Generator) -> np.ndarray:
    """A static, smooth, outdoor-coloured texture: sky above, grass below."""
    noise = rng.integers(0, 255, (H // 40, W // 40, 3), dtype=np.uint8)
    noise = cv2.GaussianBlur(cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 25)
    base = np.zeros((H, W, 3), np.float32)
    horizon = int(H * rng.uniform(0.35, 0.55))
    base[:horizon] = (150, 185, 225)
    base[horizon:] = (95, 140, 70)
    return np.clip(0.75 * base + 0.25 * noise, 0, 255).astype(np.uint8)


def make_wide(clip: np.ndarray, out: Path, rng: np.random.Generator) -> tuple[int, int, int]:
    """Write the clip into a wide video; returns where it was placed (x, y, size)."""
    size = int(rng.integers(260, 420))
    x = int(rng.integers(0, W - size))
    y = int(rng.integers(0, H - size))
    bg = background(rng)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for frame in clip:
        canvas = bg.copy()
        canvas[y : y + size, x : x + size] = cv2.resize(frame, (size, size), interpolation=cv2.INTER_CUBIC)
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    writer.release()
    return x, y, size


def hits(frames: np.ndarray, events: list[int]) -> np.ndarray:
    probs = probs_full(app._state["model"], frames_to_tensor(frames), app._state["device"])
    return np.abs(ordered_events(probs) - np.array(events[1:-1])) <= tolerance(events)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="weights/swingnet-motion.pt")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--videos", default="data/videos_160")
    p.add_argument("--clips", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/crop-eval.json")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    app._state["device"] = pick_device()
    app._state["model"] = load_checkpoint(args.checkpoint, app._state["device"])
    _, val = split_records(load_annotations(args.annotations), 1)
    val = [val[i] for i in rng.choice(len(val), size=min(args.clips, len(val)), replace=False)]

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, rec in enumerate(val):
            clip = read_video(Path(args.videos) / f"{rec['id']}.mp4")
            wide = Path(tmp) / "wide.mp4"
            x, y, size = make_wide(clip, wide, rng)
            box, _ = app.find_crop(str(wide))
            row = {"id": rec["id"], "placed": [x, y, size], "box": box,
                   "original": hits(clip, rec["events"]).tolist(),
                   "wide": hits(app.read_small(str(wide))[0], rec["events"]).tolist(),
                   "wide_crop": hits(app.read_small(str(wide), box)[0], rec["events"]).tolist()}
            if box is not None:
                # how much of the pasted clip the crop box covers
                ix = max(0, min(box[2], x + size) - max(box[0], x))
                iy = max(0, min(box[3], y + size) - max(box[1], y))
                row["coverage"] = ix * iy / size**2
            rows.append(row)
            if (n + 1) % 10 == 0:
                print(f"{n + 1}/{len(val)}", flush=True)

    Path(args.out).write_text(json.dumps(rows))
    found = [r for r in rows if r["box"] is not None]
    print(f"\n{len(rows)} clips; golfer found and cropped in {len(found)}")
    if found:
        cov = [r["coverage"] for r in found]
        print(f"crop covers the pasted clip: median {np.median(cov):.0%}, min {min(cov):.0%}")
    print(f"\n{'':12s} {'PCE':>6s}   " + " ".join(f"{e[:6]:>6s}" for e in EVENT_NAMES))
    for key in ("original", "wide", "wide_crop"):
        m = np.array([r[key] for r in rows])
        print(f"{key:12s} {m.mean():6.1%}   " + " ".join(f"{v:6.0%}" for v in m.mean(axis=0)))


if __name__ == "__main__":
    main()
