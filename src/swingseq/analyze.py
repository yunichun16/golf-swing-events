"""Error analysis for a trained checkpoint, plus inference-only variants.

Compares, without retraining:
  chunked  - clip processed in independent 64-frame chunks (how the baseline is evaluated)
  full     - the temporal model sees the whole clip at once
and two ways of turning probabilities into 8 event frames:
  argmax   - each event's most probable frame, independently
  ordered  - the most probable set of frames that respects swing order
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import EVENT_NAMES, NUM_EVENTS, GolfDB, load_annotations, split_records
from .evaluate import load_checkpoint, pick_device, predicted_events, tolerance


@torch.no_grad()
def probs_full(model, frames: torch.Tensor, device, chunk: int = 64) -> np.ndarray:
    """CNN features in chunks, then the temporal model over the whole clip."""
    model.eval()
    feats = [model.features(frames[s : s + chunk].unsqueeze(0).to(device)) for s in range(0, len(frames), chunk)]
    f = torch.cat(feats, dim=1)
    if model.temporal_kind == "lstm":
        f, _ = model.temporal(f)
    elif model.temporal_kind == "transformer":
        f = model.proj(f)
        f = model.temporal(f + model.pos[:, : f.shape[1]])
    return torch.softmax(model.head(f)[0], dim=-1).cpu().numpy()


@torch.no_grad()
def probs_chunked(model, frames: torch.Tensor, device, chunk: int = 64) -> np.ndarray:
    model.eval()
    out = [
        torch.softmax(model(frames[s : s + chunk].unsqueeze(0).to(device))[0], dim=-1).cpu().numpy()
        for s in range(0, len(frames), chunk)
    ]
    return np.concatenate(out)


def ordered_events(probs: np.ndarray) -> np.ndarray:
    """Frames t0 < t1 < ... < t7 maximising the summed log-probability (dynamic programming)."""
    logp = np.log(probs[:, :NUM_EVENTS] + 1e-12)
    T = len(logp)
    best = np.full((NUM_EVENTS, T), -np.inf)
    back = np.zeros((NUM_EVENTS, T), dtype=np.int64)
    best[0] = logp[:, 0]
    for k in range(1, NUM_EVENTS):
        # running max of best[k-1] over frames strictly before t
        run_val, run_arg = -np.inf, 0
        for t in range(1, T):
            if best[k - 1, t - 1] > run_val:
                run_val, run_arg = best[k - 1, t - 1], t - 1
            best[k, t] = run_val + logp[t, k]
            back[k, t] = run_arg
    out = np.zeros(NUM_EVENTS, dtype=np.int64)
    out[-1] = int(best[-1].argmax())
    for k in range(NUM_EVENTS - 1, 0, -1):
        out[k - 1] = back[k, out[k]]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--annotations", default="data/annotations.json")
    p.add_argument("--videos", default="data/videos_160")
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--out", default="results/baseline-errors.json")
    args = p.parse_args()

    device = pick_device()
    model = load_checkpoint(args.checkpoint, device)
    _, val = split_records(load_annotations(args.annotations), args.split)
    ds = GolfDB(val, args.videos, train=False)

    rows = []
    for i, rec in enumerate(val):
        frames = ds[i]["frames"]
        truth = np.array(rec["events"][1:-1])
        row = {"id": rec["id"], "slow": rec["slow"], "view": rec["view"], "club": rec["club"],
               "frames": len(frames), "tol": tolerance(rec["events"]), "truth": truth.tolist()}
        for ctx, fn in (("chunked", probs_chunked), ("full", probs_full)):
            probs = fn(model, frames, device)
            row[f"{ctx}_argmax"] = predicted_events(probs).tolist()
            row[f"{ctx}_ordered"] = ordered_events(probs).tolist()
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(val)}", flush=True)
    Path(args.out).write_text(json.dumps(rows))

    def err(key):
        return np.array([np.array(r[key]) - np.array(r["truth"]) for r in rows])

    tol = np.array([r["tol"] for r in rows])[:, None]
    print("\nPCE by inference variant")
    for key in ("chunked_argmax", "chunked_ordered", "full_argmax", "full_ordered"):
        hit = np.abs(err(key)) <= tol
        print(f"  {key:16s} {hit.mean():.3f}   " + " ".join(f"{v:.2f}" for v in hit.mean(axis=0)))

    for key in ("chunked_argmax", "full_ordered"):
        e = err(key)
        rel = np.abs(e) / tol
        print(f"\n{key}: error in frames (predicted - labelled), and PCE if tolerance were multiplied")
        print(f"  {'event':20s} {'median':>7s} {'|err| med':>9s} {'early%':>7s} {'x1':>5s} {'x2':>5s} {'x3':>5s} {'x5':>5s} {'x10':>5s}")
        for k, name in enumerate(EVENT_NAMES):
            print(f"  {name:20s} {np.median(e[:, k]):7.0f} {np.median(np.abs(e[:, k])):9.0f} {100 * (e[:, k] < 0).mean():7.0f} "
                  + " ".join(f"{(rel[:, k] <= m).mean():5.2f}" for m in (1, 2, 3, 5, 10)))
        hit = rel <= 1
        for field in ("slow", "view"):
            groups = sorted({r[field] for r in rows}, key=str)
            print(f"  by {field}: " + ", ".join(
                f"{g}={hit[[r[field] == g for r in rows]].mean():.3f} (n={sum(r[field] == g for r in rows)})" for g in groups))
        mask = [k for k in range(NUM_EVENTS) if k not in (0, 7)]
        print(f"  PCE without Address and Finish: {hit[:, mask].mean():.3f}")
    print("\ntolerance (frames): median", int(np.median(tol)), "min", int(tol.min()), "max", int(tol.max()))


if __name__ == "__main__":
    main()
