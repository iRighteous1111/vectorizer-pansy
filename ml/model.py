"""VectorCleanNet: lightweight flat-graphic artifact removal U-Net residual model."""

from __future__ import annotations

import struct
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.c1(x))
        h = self.c2(h)
        return x + h


class VectorCleanNet(nn.Module):
    """~145K param residual network using only Conv2d(3x3), LeakyReLU, AvgPool2d, BilinearUp."""

    def __init__(self) -> None:
        super().__init__()
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.stem = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=True)
        self.r1 = ResBlock(32)
        self.r2 = ResBlock(32)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.b1 = nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=True)
        self.b2 = ResBlock(48)
        self.b3 = nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=True)
        self.fuse = nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=True)
        self.r3 = ResBlock(32)
        self.head = nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.act(self.stem(x))
        s1 = self.r1(s0)
        s2 = self.r2(s1)

        d = self.pool(s2)
        d = self.act(self.b1(d))
        d = self.b2(d)
        d = self.act(self.b3(d))

        u = F.interpolate(d, scale_factor=2.0, mode="bilinear", align_corners=False)
        cat = torch.cat([s2, u], dim=1)
        f = self.act(self.fuse(cat))
        f = self.r3(f)
        delta = self.head(f)
        return torch.clamp(x + delta, 0.0, 1.0)

    def ordered_convs(self) -> list[nn.Conv2d]:
        return [
            self.stem,
            self.r1.c1,
            self.r1.c2,
            self.r2.c1,
            self.r2.c2,
            self.b1,
            self.b2.c1,
            self.b2.c2,
            self.b3,
            self.fuse,
            self.r3.c1,
            self.r3.c2,
            self.head,
        ]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def export_vcw(model: VectorCleanNet, out_path: Path) -> None:
    """Export deterministic little-endian binary weights (`VCW1`) for pure-Rust inference."""
    convs = model.ordered_convs()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"VCW1")
        f.write(struct.pack("<I", len(convs)))
        for conv in convs:
            w = conv.weight.detach().cpu().contiguous()
            b = conv.bias.detach().cpu().contiguous()
            out_c, in_c, kh, kw = w.shape
            assert kh == 3 and kw == 3, f"expected 3x3 kernel, got {kh}x{kw}"
            f.write(struct.pack("<II", out_c, in_c))
            f.write(w.numpy().astype("<f4").tobytes())
            f.write(b.numpy().astype("<f4").tobytes())
