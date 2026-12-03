# Golf swing event detection

Finds the 8 key moments of a golf swing (address, toe-up, mid-backswing, top,
mid-downswing, impact, mid-follow-through, finish) in a video, using a
MobileNetV2 + temporal model trained in PyTorch on GolfDB.

## Setup

    uv sync
    uv run pytest          # smoke test on synthetic clips, no data needed

## Demo

    uv run swingseq-demo      # then open http://127.0.0.1:7860

Upload a video of one swing and get the 8 key frames, their timestamps and the
model's probability curves. Trained weights are included (`weights/swingnet-motion.pt`),
so this works straight after `uv sync` with no data download. If GolfDB is set up
(below), a second tab runs the model on held-out clips next to the human labels.

## Data

GolfDB (McNally et al., CVPR Workshops 2019, https://github.com/wmcnally/golfdb,
CC BY-NC 4.0). Data is not stored in this repo. To set it up:

1. Download `data/golfDB.mat` from the GolfDB repo into `data/raw/`.
2. Download `videos_160.zip` (667 MB, linked in the GolfDB README) and unzip it to `data/videos_160/`.
3. Run `uv run python -m swingseq.prepare` to build `data/annotations.json` and check the clips.

Known label oddity: video 677 has Impact one frame after Mid-follow-through.

## Train and evaluate

    uv run swingseq-train --name baseline
    uv run swingseq-eval runs/baseline/model.pt

## Results

Validation on GolfDB split 1 (350 clips). Full training histories are in `results/`.

| Run | Training | PCE (as trained) | PCE (whole-clip context + ordered decoding) |
|---|---|---|---|
| baseline (MobileNetV2 + bi-LSTM, no augmentation) | 11,000 x 4 | 71.9% | 73.4% |
| + flip and affine augmentation | 11,000 x 4 | 73.2% | 74.5% |
| + motion stream (frame differences at lags 1 and 4), no augmentation | 11,000 x 4 | 77.3% | 78.7% |
| + motion stream and augmentation | 11,000 x 4 | 80.4% | 81.8% |
| + motion, augmentation and soft labels (sigma 0.75) | 11,000 x 4 | 76.6% | 77.9% |
| GolfDB repo reference, no augmentation | 2,000 x 22 | 71.5% | - |
| GolfDB paper, with augmentation | 2,000 x 22 | 76.1% | - |

Single seed per run. Error breakdowns: `uv run python -m swingseq.analyze runs/<name>/model.pt`.
