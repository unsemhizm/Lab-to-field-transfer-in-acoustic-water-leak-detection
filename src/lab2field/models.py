"""Network definitions.

Layer names are part of the checkpoint format (state_dict keys); do not rename attributes.
"""
from __future__ import annotations

import torch
from torch import nn


class ResBlock2D(nn.Module):
    """conv-BN-GELU-conv-BN with an identity shortcut and a final GELU."""

    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class CommonBandResNet2D(nn.Module):
    """2-D ResNet on common-band log-STFT inputs (4096 Hz, 50-1946 Hz, 1 x 129 x 129).

    ``stem_and_early`` and ``top_block`` are separate so the last block can be fine-tuned alone.
    forward() returns (logit, 256-d feature).
    """

    def __init__(self, d: int = 256, drop: float = 0.30):
        super().__init__()
        self.stem_and_early = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(), ResBlock2D(64), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(), ResBlock2D(128), nn.MaxPool2d(2),
        )
        self.top_block = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.GELU(), ResBlock2D(256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(256, d), nn.GELU())
        self.cls = nn.Linear(d, 1)

    def forward(self, x):
        feat = self.proj(self.top_block(self.stem_and_early(x)))
        return self.cls(feat).squeeze(1), feat

    def head_from_early(self, h):
        """Logit from precomputed ``stem_and_early`` activations (last-block fine-tuning)."""
        return self.cls(self.proj(self.top_block(h))).squeeze(1)


class HydrophoneResNet(nn.Module):
    """LeakNet hydrophone branch (HydroCNN) with a binary head; input 1 x 257 x 63 spectrogram, 8 kHz.

    forward() returns (logit of shape (N, 1), 256-d feature).
    """

    def __init__(self, d: int = 256, drop: float = 0.35):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(), ResBlock2D(64), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU(), ResBlock2D(128), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.GELU(), ResBlock2D(256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(256, d), nn.GELU())
        self.clf = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        f = self.head(self.enc(x))
        return self.clf(f), f


class MLPAdapter(nn.Module):
    """2048 -> 256 (GELU, dropout) -> 1 head on frozen PANNs embeddings (Appendix D, Table D2)."""

    def __init__(self, in_dim: int = 2048, hid: int = 256, drop: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hid, 1)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x)))).squeeze(1)


def ladder_mlp(d: int) -> nn.Sequential:
    """d -> 128 (LayerNorm, GELU, dropout 0.25) -> 1 classifier of the split ladder (Table A3)."""
    return nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 1))


@torch.no_grad()
def batched_forward(model: nn.Module, X: torch.Tensor, bs: int = 256, amp: bool = False):
    """Evaluation-mode forward pass in batches; returns concatenated (logits, features) as float32."""
    model.eval()
    logits, feats = [], []
    for i in range(0, len(X), bs):
        if amp:
            with torch.amp.autocast("cuda"):
                lg, ft = model(X[i:i + bs])
        else:
            lg, ft = model(X[i:i + bs])
        logits.append(lg.float())
        feats.append(ft.float())
    return torch.cat(logits), torch.cat(feats)
