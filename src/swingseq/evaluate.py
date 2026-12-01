"""Evaluation: Percentage of Correct Events (PCE), the GolfDB metric."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .data import EVENT_NAMES, NUM_EVENTS, GolfDB, load_annotations, split_records
from .model import SwingEventNet


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_probs(model, frames: torch.Tensor, device, seq_len: int = 64) -> np.ndarray:
    """Run a whole clip (T, 3, H, W) through the model in chunks -> (T, 9) probabilities."""
    model.eval()
    out = []
    for start in range(0, len(frames), seq_len):
        chunk = frames[start : start + seq_len].unsqueeze(0).to(device)
        out.append(torch.softmax(model(chunk)[0], dim=-1).cpu().numpy())
    return np.concatenate(out)


def predicted_events(probs: np.ndarray) -> np.ndarray:
    """For each of the 8 events, the frame where its probability peaks."""
    return probs[:, :NUM_EVENTS].argmax(axis=0)


def tolerance(events: list[int]) -> int:
    """GolfDB tolerance: (frames from Address to Impact) / 30, at least 1 frame."""
    address, impact = events[1], events[6]
    return int(max(np.round((impact - address) / 30), 1))


def correct_events(probs: np.ndarray, events: list[int]) -> np.ndarray:
    """Boolean per event: predicted frame within tolerance of the labelled frame."""
    truth = np.array(events[1:-1])
    return np.abs(predicted_events(probs) - truth) <= tolerance(events)


def evaluate(model, records, video_dir, device, seq_len: int = 64) -> dict:
    ds = GolfDB(records, video_dir, train=False)
    hits = []
    for i in range(len(ds)):
        item = ds[i]
        probs = predict_probs(model, item["frames"], device, seq_len)
        hits.append(correct_events(probs, records[i]["events"]))
    hits = np.array(hits)
    return {
        "pce": float(hits.mean()),
        "per_event": {n: float(v) for n, v in zip(EVENT_NAMES, hits.mean(axis=0))},
        "videos": len(ds),
    }


def load_checkpoint(path: str, device) -> SwingEventNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = SwingEventNet(pretrained=False, **ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on one GolfDB fold")
    p.add_argument("checkpoint")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--videos", default="data/videos_160")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N videos")
    args = p.parse_args()

    device = pick_device()
    model = load_checkpoint(args.checkpoint, device)
    _, val = split_records(load_annotations(args.annotations), args.split)
    if args.limit:
        val = val[: args.limit]
    print(json.dumps(evaluate(model, val, args.videos, device, args.seq_len), indent=2))


if __name__ == "__main__":
    main()
