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
so this works straight after `uv sync` with no data download. With auto-crop on
(the default), a pretrained person detector finds the golfer and crops the video
first; its weights (74 MB) are downloaded by torchvision on first use. If GolfDB is set up
(below), a second tab runs the model on held-out clips next to the human labels.

![The demo on one of my own phone videos: the uploaded clip, the eight key frames with their frame numbers and times, the probability of each event over time, and the crop the model used](docs/demo.png)

The screenshot shows the "Your video" tab on one of my own phone videos.

### Labelling your own clips

The demo's "Label a video" tab steps through a clip frame by frame (numbered the
way the model counts them), lets you mark the 8 events, scores the model against
your labels, and saves them to `labels/<name>.json`.

    uv run python -m swingseq.label_eval --videos <folder with the videos>

scores the model against every saved label file (the videos are matched by name
and are not part of this repo).

## Data

GolfDB (McNally et al., CVPR Workshops 2019, https://github.com/wmcnally/golfdb,
CC BY-NC 4.0). Data is not stored in this repo. One command fetches it:

    uv run swingseq-data

This downloads the labels from the GolfDB repo and the preprocessed 160x160 clips
(about 700 MB) from the authors' Google Drive link, checks the archive holds only
the 1,400 expected clips, unpacks it to `data/videos_160/` and builds
`data/annotations.json`. It skips anything already present. If Google Drive
refuses the download (it sometimes rate-limits popular files), the script says
where to put a manually downloaded `videos_160.zip`.

Known label oddity: video 677 has Impact one frame after Mid-follow-through.

## Train and evaluate

    uv run swingseq-train --name baseline
    uv run swingseq-train --name motion-aug --motion --flip --affine    # best model
    uv run swingseq-eval runs/motion-aug/model.pt

Add `--split 2` to hold out a different fold, and `--label-sigma 0.75` for the
soft-label run. One run is 11,000 iterations at batch size 4, about one to two
hours on an Apple M1 Pro (MPS).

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

Second fold (split 2 held out, same settings): baseline 71.1%, motion + augmentation
79.6%, a gain of 8.5 points on both folds.

![Accuracy by event, baseline and best model](figures/fig2_per_event.png)

Most of the gain is at Address and Finish, the two events where the golfer is
nearly still and a single frame says little; the motion stream is what helps there.
Soft labels made things worse.

Single seed per run. Error breakdowns: `uv run python -m swingseq.analyze runs/<name>/model.pt`.

## Auto-crop check

    uv run python -m swingseq.crop_eval --clips 60

GolfDB has no uncropped videos, so this pastes 60 validation clips into 1280x720
frames with the golfer small, then runs the best model three ways.

| Input | PCE |
|---|---|
| Original GolfDB clip | 80.6% |
| Golfer small in a wide frame, no crop | 1.0% |
| Same, with auto-crop | 77.9% |

## Own phone videos

Three of my own phone clips, labelled by hand in the demo's labelling tab
(`labels/*.json`, scores in `results/own-clips.json`): the model places 18 of 24
events within one frame of my labels. Toe-up, mid-backswing, top, impact and
mid-follow-through are right on all three clips, mid-downswing on two, address
on one and finish on none, the same pattern as on GolfDB.

## Figures

    uv run python -m swingseq.figures     # redraws figures/*.png from results/

## Layout

    src/swingseq/   data.py, model.py, train.py, evaluate.py, analyze.py   training and evaluation
                    crop.py, crop_eval.py                                  auto-crop and its check
                    app.py, label_eval.py                                  demo, labelling and scoring
                    download.py, prepare.py, figures.py                    data and figures
    weights/        trained best model (motion + augmentation, fold 1)
    results/        training histories and evaluation outputs
    labels/         hand labels for my own clips
    PROPOSAL.md     proposal and progress statement

## Citation

McNally, W., Vats, K., Pinto, T., Dulhanty, C., McPhee, J., Wong, A. (2019).
GolfDB: A Video Database for Golf Swing Sequencing. CVPR Workshops.
https://arxiv.org/abs/1903.06528
