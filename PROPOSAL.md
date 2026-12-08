# Proposal / progress report

**Project:** Finding the key moments of a golf swing in video

**Question.** Can a small video model locate the 8 standard events of a golf
swing (address, toe-up, mid-backswing, top, mid-downswing, impact,
mid-follow-through, finish) to within a frame or two, and which modelling
choices matter most?

**Data.** GolfDB (McNally et al., CVPR Workshops 2019): 1,400 labelled swing
videos from YouTube, 160x160 pixels, mixed real-time and slow motion.
https://github.com/wmcnally/golfdb

**Model.** PyTorch. An ImageNet-pretrained MobileNetV2 reads each frame and a
bidirectional LSTM reads the sequence, giving a 9-way prediction per frame
(8 events or "no event"). I fine-tune it on GolfDB. The metric is the dataset's
standard one, the percentage of events placed within a small tolerance (PCE).

**Progress so far** (validation on split 1, 350 clips, one run each):

| Model | PCE |
|---|---|
| Baseline, reproducing the paper's setting | 71.9% |
| + flip and affine augmentation | 73.2% |
| + motion input (frame differences) | 77.3% |
| + motion input and augmentation | 80.4% |
| + motion input, augmentation and soft labels | 76.6% |

An error analysis of the baseline showed that almost all the lost accuracy was
on Address and Finish (about 20% each, against about 90% for the other six
events). These are the moments where the golfer is nearly still, and they are
defined by motion starting and stopping. Adding frame differences as a second
input, with augmentation, raised them to 42% and 45%. Soft training labels,
aimed at the same two events, made the model worse.

A Gradio web demo is working: upload a swing video and get the 8 key frames,
their timestamps and the model's probability curves.

**Remaining work.**

1. *Automatic cropping for the demo.* The model was trained on clips cropped
   tightly around the golfer, and its predictions shift when the golfer is small
   in the frame, as in most phone videos. I am adding a person detector that
   finds the golfer and crops before the model runs.
2. *Testing on my own videos.* Running the demo on swing videos I record myself,
   to see how the model behaves outside the benchmark.
3. *Checking the main result.* Each model has been trained once and evaluated on
   one of the dataset's four folds. If time allows, I will repeat the baseline
   and the best model on a second fold.
4. *The written report.*

**Tools.** Developed with Claude Code; all work is tracked in git.
