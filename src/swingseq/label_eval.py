"""Score the model against hand-labelled clips saved by the demo's labelling tab.

    uv run python -m swingseq.label_eval --videos ~/Desktop

Each labels/<name>.json is matched to a video called <name>.<ext> in --videos.
The videos themselves are not part of the repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import app
from .analyze import ordered_events, probs_full
from .data import EVENT_NAMES, frames_to_tensor
from .evaluate import load_checkpoint, pick_device, tolerance


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True, help="folder holding the labelled videos")
    p.add_argument("--labels", default="labels")
    p.add_argument("--checkpoint", default="weights/swingnet-motion.pt")
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--out", default="results/own-clips.json")
    args = p.parse_args()

    app._state["device"] = pick_device()
    app._state["model"] = load_checkpoint(args.checkpoint, app._state["device"])
    videos = {f.stem: f for f in Path(args.videos).expanduser().iterdir() if f.suffix.lower() in (".mov", ".mp4", ".m4v")}

    rows = []
    for path in sorted(Path(args.labels).glob("*.json")):
        rec = json.loads(path.read_text())
        video = videos.get(rec["name"])
        if video is None:
            print(f"{rec['name']}: no video found in {args.videos}, skipped")
            continue
        box = None if args.no_crop else app.find_crop(str(video))[0]
        small, _ = app.read_small(str(video), box)
        probs = probs_full(app._state["model"], frames_to_tensor(small), app._state["device"])
        predicted = [int(x) for x in ordered_events(probs)]
        labels = rec["events"]
        tol = tolerance([0, *labels, len(small) - 1])
        err = [m - y for m, y in zip(predicted, labels)]
        rows.append({"name": rec["name"], "frames": len(small), "cropped": box is not None, "labels": labels,
                     "predicted": predicted, "error": err, "tolerance": tol,
                     "within": [abs(e) <= tol for e in err], "within_1": [abs(e) <= 1 for e in err]})

    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"\n{'clip':12s} {'tol':>3s}  " + " ".join(f"{e[:6]:>6s}" for e in EVENT_NAMES) + "   within tol   within 1")
    for r in rows:
        print(f"{r['name']:12s} {r['tolerance']:3d}  " + " ".join(f"{e:+6d}" for e in r["error"])
              + f"   {sum(r['within'])}/8          {sum(r['within_1'])}/8")
    if rows:
        w = np.array([r["within"] for r in rows])
        w1 = np.array([r["within_1"] for r in rows])
        print(f"\ntotal within each clip's tolerance: {w.sum()} of {w.size};  within 1 frame: {w1.sum()} of {w1.size}")
        print("within 1 frame, by event: " + " ".join(f"{e[:6]}={int(v)}/{len(rows)}" for e, v in zip(EVENT_NAMES, w1.sum(axis=0))))


if __name__ == "__main__":
    main()
