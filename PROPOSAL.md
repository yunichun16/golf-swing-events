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

The main gain repeated on a second fold: with fold 2 held out, the baseline
scored 71.1% and the motion model with augmentation 79.6%, the same 8.5-point
improvement as on fold 1.

A Gradio web demo is working: upload a swing video and get the 8 key frames,
their timestamps and the model's probability curves. Because the model expects
the golfer to fill the frame, the demo first finds the golfer with a pretrained
person detector and crops to them. On a synthetic test with the golfer small in
a wide frame, this raised accuracy from 1.0% to 77.9% (80.6% on the original
clips). The demo also has a labelling tab, which I used to hand-label three of
my own phone videos; the model placed 18 of 24 events within one frame of my
labels, with the misses concentrated on Address and Finish.

**Remaining work.** The written report, and labelling a few more of my own
clips if time allows.

**Tools.** Developed with Claude Code; all work is tracked in git.
