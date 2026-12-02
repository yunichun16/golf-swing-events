"""GolfDB annotations and video loading.

Annotations live in a JSON file (see prepare.py), one record per video:
    {"id": 0, "events": [10 frame numbers], "split": 1, "slow": 0, ...}
`events` holds the clip start, the 8 swing events, and the clip end, as frame
numbers relative to the first frame of the preprocessed clip.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EVENT_NAMES = [
    "Address",
    "Toe-up",
    "Mid-backswing",
    "Top",
    "Mid-downswing",
    "Impact",
    "Mid-follow-through",
    "Finish",
]
NUM_EVENTS = len(EVENT_NAMES)
NO_EVENT = NUM_EVENTS  # class index for "no event on this frame"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_annotations(path: str | Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def read_video(path: str | Path) -> np.ndarray:
    """Decode a whole clip to a uint8 array of shape (T, H, W, 3), RGB."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"could not read any frames from {path}")
    return np.stack(frames)


def frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 3, H, W) float, ImageNet-normalised."""
    x = frames.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def frame_labels(events: list[int], num_frames: int) -> np.ndarray:
    """Per-frame class: 0..7 on the 8 event frames, NO_EVENT elsewhere."""
    labels = np.full(num_frames, NO_EVENT, dtype=np.int64)
    for cls, frame in enumerate(events[1:-1]):
        labels[min(max(int(frame), 0), num_frames - 1)] = cls
    return labels


def soft_targets(events: list[int], num_frames: int, sigma: float) -> np.ndarray:
    """Per-frame target distribution (T, 9): each event is a small Gaussian bump in time.

    A hard label says one frame is the event and its near-identical neighbours are
    not. Here neighbours share the credit, and "no event" takes whatever is left.
    `sigma` is in units of the clip's scoring tolerance, so slow-motion clips,
    where the same moment spans more frames, get proportionally wider bumps.
    """
    address, impact = events[1], events[6]
    width = sigma * max(round((impact - address) / 30), 1)
    t = np.arange(num_frames, dtype=np.float32)[:, None]
    centres = np.clip(np.array(events[1:-1], dtype=np.float32), 0, num_frames - 1)[None, :]
    bumps = np.exp(-((t - centres) ** 2) / (2 * width**2))
    bumps[bumps < 0.01] = 0
    total = bumps.sum(axis=1, keepdims=True)
    bumps = bumps / np.maximum(total, 1)  # where events overlap, share one unit of probability
    return np.concatenate([bumps, 1 - bumps.sum(axis=1, keepdims=True)], axis=1).astype(np.float32)


def random_affine(frames: np.ndarray, degrees: float = 5.0, scale: float = 0.05, shift: float = 0.05) -> np.ndarray:
    """One random small rotation, zoom and shift, applied identically to every frame of a clip."""
    h, w = frames.shape[1:3]
    m = cv2.getRotationMatrix2D(
        (w / 2, h / 2), np.random.uniform(-degrees, degrees), 1 + np.random.uniform(-scale, scale)
    )
    m[0, 2] += np.random.uniform(-shift, shift) * w
    m[1, 2] += np.random.uniform(-shift, shift) * h
    return np.stack([cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REPLICATE) for f in frames])


class GolfDB(Dataset):
    """Swing clips with per-frame event labels.

    train=True  -> a random window of `seq_len` frames (wrapping around the
                   clip, as in the GolfDB paper), with optional horizontal flip and small affine jitter.
    train=False -> the whole clip, for evaluation.
    """

    def __init__(
        self,
        annotations: list[dict],
        video_dir: str | Path,
        seq_len: int = 64,
        train: bool = True,
        flip: bool = False,
        affine: bool = False,
        label_sigma: float = 0.0,
    ):
        self.records = annotations
        self.video_dir = Path(video_dir)
        self.seq_len = seq_len
        self.train = train
        self.flip = flip
        self.affine = affine
        self.label_sigma = label_sigma

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        frames = read_video(self.video_dir / f"{rec['id']}.mp4")
        labels = frame_labels(rec["events"], len(frames))
        targets = None
        if self.train and self.label_sigma > 0:
            targets = soft_targets(rec["events"], len(frames), self.label_sigma)
        if self.train:
            start = np.random.randint(len(frames))
            idxs = (start + np.arange(self.seq_len)) % len(frames)
            frames, labels = frames[idxs], labels[idxs]
            if targets is not None:
                targets = targets[idxs]
            if self.flip and np.random.rand() < 0.5:
                frames = frames[:, :, ::-1]
            if self.affine:
                frames = random_affine(np.ascontiguousarray(frames))
        item = {
            "frames": frames_to_tensor(np.ascontiguousarray(frames)),
            "labels": torch.from_numpy(labels),
            "id": rec["id"],
        }
        if targets is not None:
            item["targets"] = torch.from_numpy(targets)
        return item


def split_records(annotations: list[dict], split: int) -> tuple[list[dict], list[dict]]:
    """GolfDB's 4-fold convention: fold `split` is held out for validation."""
    train = [r for r in annotations if r["split"] != split]
    val = [r for r in annotations if r["split"] == split]
    return train, val
