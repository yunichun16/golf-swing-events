# Golf swing event detection

Finds the 8 key moments of a golf swing (address, toe-up, mid-backswing, top,
mid-downswing, impact, mid-follow-through, finish) in a video, using a
MobileNetV2 + temporal model trained in PyTorch on GolfDB.

## Setup

    uv sync
    uv run pytest          # smoke test on synthetic clips, no data needed

## Data

GolfDB (McNally et al., CVPR Workshops 2019, https://github.com/wmcnally/golfdb,
CC BY-NC 4.0). Data is not stored in this repo; see `data/` instructions (to come).

## Train and evaluate

    uv run swingseq-train --name baseline
    uv run swingseq-eval runs/baseline/model.pt
