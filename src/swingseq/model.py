"""Swing event detector: per-frame CNN features, then a temporal model."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .data import NUM_EVENTS


MOTION_LAGS = (1, 4)  # frame gaps for the difference images; the longer one helps slow motion


def frame_differences(x: torch.Tensor) -> torch.Tensor:
    """(B, T, 3, H, W) -> (B, T, 6, H, W): each frame minus the frame 1 and 4 steps earlier.

    Frames without an earlier frame at that lag get zeros.
    """
    diffs = []
    for lag in MOTION_LAGS:
        d = torch.zeros_like(x)
        if x.shape[1] > lag:
            d[:, lag:] = x[:, lag:] - x[:, :-lag]
        diffs.append(d)
    return torch.cat(diffs, dim=2)


class MotionEncoder(nn.Sequential):
    """Small CNN, trained from scratch, that summarises where the image is changing."""

    def __init__(self, out: int = 128):
        layers, c_in = [], 3 * len(MOTION_LAGS)
        for c_out, k in ((32, 5), (64, 3), (128, 3), (out, 3)):
            layers += [nn.Conv2d(c_in, c_out, k, stride=2, padding=k // 2, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
            c_in = c_out
        super().__init__(*layers)


class SwingEventNet(nn.Module):
    """MobileNetV2 per frame (+ optional motion stream) -> temporal model -> 9 classes per frame.

    temporal: "lstm" (bidirectional, the GolfDB baseline), "transformer",
              or "none" (each frame classified on its own).
    """

    def __init__(
        self,
        temporal: str = "lstm",
        hidden: int = 256,
        layers: int = 1,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        freeze_layers: int = 10,
        motion: bool = False,
        dropout: float = 0.5,
        max_len: int = 2048,
    ):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = mobilenet_v2(weights=weights).features
        feat = 1280
        self.motion = MotionEncoder() if motion else None
        if motion:
            feat += 128
        # The first `freeze_layers` backbone blocks stay fixed (10 in the GolfDB
        # paper). They hold the largest activations, so this also saves memory.
        self.frozen = len(self.backbone) if freeze_backbone else min(freeze_layers, len(self.backbone))
        for p in self.backbone[: self.frozen].parameters():
            p.requires_grad = False
        self.drop = nn.Dropout(dropout)
        self.temporal_kind = temporal

        if temporal == "lstm":
            self.temporal = nn.LSTM(feat, hidden, layers, batch_first=True, bidirectional=True)
            out = 2 * hidden
        elif temporal == "transformer":
            self.proj = nn.Linear(feat, hidden)
            self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(
                hidden, nhead=4, dim_feedforward=2 * hidden, dropout=0.1, batch_first=True
            )
            self.temporal = nn.TransformerEncoder(layer, num_layers=max(layers, 2))
            out = hidden
        elif temporal == "none":
            self.temporal = None
            out = feat
        else:
            raise ValueError(f"unknown temporal model: {temporal}")
        self.head = nn.Linear(out, NUM_EVENTS + 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone[: self.frozen].eval()  # keep batch-norm statistics fixed
        return self

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> (B, T, 1280), or 1408 with the motion stream"""
        b, t = x.shape[:2]
        if self.motion is not None:
            m = self.motion(frame_differences(x).flatten(0, 1)).mean(dim=(2, 3)).view(b, t, -1)
            return torch.cat([self._appearance(x), m], dim=-1)
        return self._appearance(x)

    def _appearance(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        x = x.flatten(0, 1)
        with torch.no_grad():
            x = self.backbone[: self.frozen](x)
        x = self.backbone[self.frozen :](x).mean(dim=(2, 3))
        return x.view(b, t, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> logits (B, T, 9)"""
        f = self.drop(self.features(x))
        if self.temporal_kind == "lstm":
            f, _ = self.temporal(f)
        elif self.temporal_kind == "transformer":
            f = self.proj(f)
            f = self.temporal(f + self.pos[:, : f.shape[1]])
        return self.head(f)
