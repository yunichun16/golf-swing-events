"""Train a swing event detector on one GolfDB fold."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import NUM_EVENTS, GolfDB, load_annotations, split_records
from .evaluate import evaluate, pick_device
from .model import SwingEventNet


def _seed_worker(worker_id: int) -> None:
    # Each worker needs its own numpy seed, or all workers pick the same windows.
    np.random.seed(torch.initial_seed() % 2**32)


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Class-weighted cross-entropy against a target distribution; equals the usual
    weighted cross-entropy when the targets are one-hot."""
    w = targets * weights
    return -(w * torch.log_softmax(logits, dim=-1)).sum() / w.sum()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="baseline", help="run name; outputs go to runs/<name>/")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--videos", default="data/videos_160")
    p.add_argument("--split", type=int, default=1, help="fold held out for validation")
    p.add_argument("--temporal", default="lstm", choices=["lstm", "transformer", "none"])
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--freeze-layers", type=int, default=10, help="backbone blocks kept fixed")
    p.add_argument("--motion", action="store_true", help="add a frame-difference stream")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--flip", action="store_true", help="random horizontal flip")
    p.add_argument("--affine", action="store_true", help="random small rotation, zoom and shift")
    p.add_argument("--label-sigma", type=float, default=0.0,
                   help="soft labels: Gaussian width in units of the scoring tolerance (0 = hard labels)")
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--train-limit", type=int, default=0, help="use only N training videos")
    p.add_argument("--val-limit", type=int, default=0, help="use only N validation videos")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_recs, val_recs = split_records(load_annotations(args.annotations), args.split)
    if args.train_limit:
        train_recs = train_recs[: args.train_limit]
    if args.val_limit:
        val_recs = val_recs[: args.val_limit]

    loader = DataLoader(
        GolfDB(train_recs, args.videos, seq_len=args.seq_len, train=True, flip=args.flip, affine=args.affine,
               label_sigma=args.label_sigma),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=_seed_worker,
    )

    model_args = dict(
        temporal=args.temporal,
        hidden=args.hidden,
        layers=args.layers,
        freeze_backbone=args.freeze_backbone,
        freeze_layers=args.freeze_layers,
        motion=args.motion,
    )
    model = SwingEventNet(pretrained=not args.no_pretrained, **model_args).to(device)

    # Event frames are rare (8 per clip), so weight them up as in the GolfDB paper.
    weights = torch.full((NUM_EVENTS + 1,), 1 / 8, device=device)
    weights[NUM_EVENTS] = 1 / 35
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam((q for q in model.parameters() if q.requires_grad), lr=args.lr)

    print(f"device={device} train={len(train_recs)} val={len(val_recs)} args={vars(args)}")
    history = {"args": vars(args), "loss": [], "eval": []}
    it, t0, running = 0, time.time(), []
    while it < args.iterations:
        for batch in loader:
            model.train()
            frames = batch["frames"].to(device)
            labels = batch["labels"].to(device)
            if "targets" in batch:
                loss = soft_cross_entropy(model(frames), batch["targets"].to(device), weights)
            else:
                loss = criterion(model(frames).flatten(0, 1), labels.flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            it += 1
            running.append(loss.item())

            if it % 10 == 0 or it == args.iterations:
                rate = (time.time() - t0) / it
                mean = float(np.mean(running))
                history["loss"].append({"iteration": it, "loss": mean})
                print(f"it {it:5d}/{args.iterations}  loss {mean:.4f}  {rate:.2f}s/it", flush=True)
                running = []

            if it % args.eval_every == 0 or it == args.iterations:
                result = evaluate(model, val_recs, args.videos, device, args.seq_len)
                result["iteration"] = it
                history["eval"].append(result)
                print(f"   eval PCE {result['pce']:.3f} on {result['videos']} videos", flush=True)
                torch.save(
                    {"state_dict": model.state_dict(), "model_args": model_args},
                    out_dir / "model.pt",
                )
                history["seconds"] = time.time() - t0
                (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            if it >= args.iterations:
                break


if __name__ == "__main__":
    main()
