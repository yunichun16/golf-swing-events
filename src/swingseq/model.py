"""Swing event detector: per-frame CNN features, then a temporal model."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .data import NUM_EVENTS


class SwingEventNet(nn.Module):
    """MobileNetV2 per frame -> temporal model -> 9 classes per frame.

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
        dropout: float = 0.5,
        max_len: int = 2048,
    ):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = mobilenet_v2(weights=weights).features
        feat = 1280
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
        """(B, T, 3, H, W) -> (B, T, 1280)"""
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
