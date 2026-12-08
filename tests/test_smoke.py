"""End-to-end check on tiny synthetic clips: data -> model -> loss -> PCE."""

import cv2
import numpy as np
import torch

from swingseq.data import NO_EVENT, NUM_EVENTS, GolfDB, frame_labels
from swingseq.evaluate import correct_events, evaluate, tolerance
from swingseq.model import SwingEventNet


def make_clip(path, frames=40, size=64):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (size, size))
    rng = np.random.default_rng(0)
    for _ in range(frames):
        w.write(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))
    w.release()


def records(tmp_path, n=2):
    recs = []
    for i in range(n):
        make_clip(tmp_path / f"{i}.mp4")
        recs.append({"id": i, "events": [0, 4, 8, 12, 16, 20, 24, 28, 32, 39], "split": 1})
    return recs


def test_frame_labels():
    labels = frame_labels([0, 4, 8, 12, 16, 20, 24, 28, 32, 39], 40)
    assert (labels != NO_EVENT).sum() == NUM_EVENTS
    assert labels[4] == 0 and labels[32] == 7


def test_pce_perfect_and_wrong():
    events = [0, 4, 8, 12, 16, 20, 24, 28, 32, 39]
    probs = np.zeros((40, NUM_EVENTS + 1))
    for cls, f in enumerate(events[1:-1]):
        probs[f, cls] = 1
    assert tolerance(events) == 1
    assert correct_events(probs, events).all()
    assert not correct_events(np.roll(probs, 3, axis=0), events).any()


def test_train_step_and_eval(tmp_path):
    recs = records(tmp_path)
    ds = GolfDB(recs, tmp_path, seq_len=16, train=True, flip=True, affine=True)
    item = ds[0]
    assert item["frames"].shape == (16, 3, 64, 64)

    for temporal in ["lstm", "transformer", "none"]:
        model = SwingEventNet(temporal=temporal, hidden=32, pretrained=False)
        logits = model(item["frames"].unsqueeze(0))
        assert logits.shape == (1, 16, NUM_EVENTS + 1)
        torch.nn.functional.cross_entropy(logits[0], item["labels"]).backward()

    motion = SwingEventNet(hidden=32, pretrained=False, motion=True)
    assert motion(item["frames"].unsqueeze(0)).shape == (1, 16, NUM_EVENTS + 1)

    result = evaluate(model, recs, tmp_path, torch.device("cpu"), seq_len=16)
    assert 0 <= result["pce"] <= 1 and result["videos"] == 2


def test_frame_differences():
    from swingseq.model import frame_differences

    x = torch.arange(6.0).view(1, 6, 1, 1, 1).expand(1, 6, 3, 2, 2)
    d = frame_differences(x)
    assert d.shape == (1, 6, 6, 2, 2)
    assert d[0, 0].abs().sum() == 0  # no earlier frame
    assert (d[0, 5, :3] == 1).all() and (d[0, 5, 3:] == 4).all()
    assert (d[0, 2, 3:] == 0).all()  # lag 4 not available yet


def test_soft_targets_and_loss():
    from swingseq.data import soft_targets
    from swingseq.train import soft_cross_entropy

    events = [0, 4, 8, 12, 16, 20, 24, 28, 32, 39]
    y = soft_targets(events, 40, sigma=0.75)
    assert y.shape == (40, NUM_EVENTS + 1)
    assert np.allclose(y.sum(axis=1), 1, atol=1e-5) and (y >= 0).all()
    assert y[4, 0] == 1 and 0 < y[5, 0] < 1 and y[36, NO_EVENT] == 1
    assert (y[:, :NUM_EVENTS].argmax(axis=0) == np.array(events[1:-1])).all()

    # with one-hot targets it matches PyTorch's weighted cross-entropy
    logits = torch.randn(40, NUM_EVENTS + 1)
    labels = torch.from_numpy(frame_labels(events, 40))
    weights = torch.rand(NUM_EVENTS + 1) + 0.1
    hard = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
    onehot = torch.nn.functional.one_hot(labels, NUM_EVENTS + 1).float()
    assert torch.allclose(soft_cross_entropy(logits, onehot, weights), hard, atol=1e-5)


def test_choose_golfer_and_square_crop():
    from swingseq.crop import choose_golfer, padded_square

    golfer = np.array([500.0, 200, 600, 500])
    frames = [np.array([golfer + i, [50, 300, 80, 380]]) for i in range(8)]  # golfer + small bystander
    frames[3] = np.array([[1000.0, 100, 1200, 700]])  # one frame where someone walks past, larger
    frames.append(np.zeros((0, 4)))  # one frame with nobody
    box = choose_golfer(frames)
    assert box is not None and box[0] >= 500 and box[2] <= 608  # the passer-by is ignored
    x1, y1, x2, y2 = padded_square(box, 1280, 720)
    assert x2 - x1 == y2 - y1 and 0 <= x1 and x2 <= 1280 and 0 <= y1 and y2 <= 720
    assert x1 < 500 and x2 > 608  # room for the club
    assert choose_golfer([np.zeros((0, 4))] * 9) is None
