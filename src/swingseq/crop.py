"""Find the golfer in a video and choose one crop box for the whole clip.

GolfDB clips are cropped tightly around the golfer, so the event model expects
the golfer to fill the frame. Phone videos usually do not look like that. This
module runs a pretrained person detector (torchvision Faster R-CNN, COCO) on a
few frames, picks the person who is consistently largest, and returns one fixed
box with room for the club.
"""

from __future__ import annotations

import numpy as np
import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)

PERSON = 1  # COCO class id
MIN_SCORE = 0.6
SAMPLES = 12  # frames inspected per clip
# Room added around the union of the golfer's boxes, as a fraction of its size.
# The club reaches well outside the body sideways and overhead.
PAD_SIDE, PAD_TOP, PAD_BOTTOM = 0.45, 0.25, 0.08
ALREADY_LARGE = 0.5  # golfer height as a fraction of frame height above which no crop is applied

_detector = None


def load_detector(device: torch.device):
    global _detector
    if _detector is None:
        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
        _detector = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).eval()
    return _detector.to(device)


@torch.no_grad()
def detect_people(frames_rgb: list[np.ndarray], device: torch.device) -> list[np.ndarray]:
    """For each frame, person boxes as an (N, 4) array of x1, y1, x2, y2."""
    model = load_detector(device)
    batch = [torch.from_numpy(f).permute(2, 0, 1).float().div(255).to(device) for f in frames_rgb]
    out = []
    for det in model(batch):
        keep = (det["labels"] == PERSON) & (det["scores"] >= MIN_SCORE)
        out.append(det["boxes"][keep].cpu().numpy())
    return out


def choose_golfer(boxes_per_frame: list[np.ndarray]) -> np.ndarray | None:
    """The union of one person's boxes across frames, or None if nobody is found reliably.

    The golfer is taken to be the largest person in each frame. Frames where the
    largest person is somewhere else (a spectator walking past, a false hit) are
    dropped by comparing each box's centre with the median centre.
    """
    largest = []
    for boxes in boxes_per_frame:
        if len(boxes):
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            largest.append(boxes[areas.argmax()])
    if len(largest) < max(3, len(boxes_per_frame) // 3):
        return None
    largest = np.array(largest)
    centres = np.stack([(largest[:, 0] + largest[:, 2]) / 2, (largest[:, 1] + largest[:, 3]) / 2], axis=1)
    median = np.median(centres, axis=0)
    size = np.median(largest[:, 3] - largest[:, 1])
    near = np.linalg.norm(centres - median, axis=1) < 0.6 * size
    if near.sum() < 3:
        return None
    kept = largest[near]
    return np.array([kept[:, 0].min(), kept[:, 1].min(), kept[:, 2].max(), kept[:, 3].max()])


def padded_square(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Add room for the club, make the box square, and keep it inside the frame."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 - PAD_SIDE * w, x2 + PAD_SIDE * w
    y1, y2 = y1 - PAD_TOP * h, y2 + PAD_BOTTOM * h
    side = min(max(x2 - x1, y2 - y1), width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = min(max(cx - side / 2, 0), width - side)
    y1 = min(max(cy - side / 2, 0), height - side)
    return int(round(x1)), int(round(y1)), int(round(x1 + side)), int(round(y1 + side))


def golfer_crop(frames_rgb: list[np.ndarray], device: torch.device) -> tuple[int, int, int, int] | None:
    """Crop box (x1, y1, x2, y2) for a clip, from a handful of its frames.

    Returns None when no golfer is found or the golfer already fills the frame,
    in which case the caller should use the frames as they are.
    """
    h, w = frames_rgb[0].shape[:2]
    # The detector runs on the CPU: a dozen small frames is quick, and some of its
    # operations are not available on every accelerator.
    box = choose_golfer(detect_people(frames_rgb, torch.device("cpu")))
    if box is None:
        return None
    # A golfer who already spans half the frame height is at about the scale the
    # model was trained on; cropping further would only risk cutting off the club.
    if (box[3] - box[1]) >= ALREADY_LARGE * h:
        return None
    return padded_square(box, w, h)
