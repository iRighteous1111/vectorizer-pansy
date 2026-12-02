"""StructureHintNet: lightweight 2-head U-Net predicting sharp-corner & straight-edge hints."""

from __future__ import annotations

import struct
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ResBlock


class StructureHintNet(nn.Module):
    """~74K param 2-channel predictor: ch0 = corner heatmap, ch1 = straight-vs-curve probability."""

    def __init__(self) -> None:
        super().__init__()
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.stem = nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=True)
        self.r1 = ResBlock(24)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.b1 = nn.Conv2d(24, 36, kernel_size=3, padding=1, bias=True)
        self.b2 = ResBlock(36)
        self.b3 = nn.Conv2d(36, 24, kernel_size=3, padding=1, bias=True)
        self.fuse = nn.Conv2d(48, 24, kernel_size=3, padding=1, bias=True)
        self.r2 = ResBlock(24)
        self.head = nn.Conv2d(24, 2, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.act(self.stem(x))
        s1 = self.r1(s0)

        d = self.pool(s1)
        d = self.act(self.b1(d))
        d = self.b2(d)
        d = self.act(self.b3(d))

        u = F.interpolate(d, scale_factor=2.0, mode="bilinear", align_corners=False)
        cat = torch.cat([s1, u], dim=1)
        f = self.act(self.fuse(cat))
        f = self.r2(f)
        return torch.sigmoid(self.head(f))

    def ordered_convs(self) -> list[nn.Conv2d]:
        return [
            self.stem,
            self.r1.c1,
            self.r1.c2,
            self.b1,
            self.b2.c1,
            self.b2.c2,
            self.b3,
            self.fuse,
            self.r2.c1,
            self.r2.c2,
            self.head,
        ]


def export_struct_vcw(model: StructureHintNet, out_path: Path) -> None:
    convs = model.ordered_convs()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"VCW1")
        f.write(struct.pack("<I", len(convs)))
        for conv in convs:
            w = conv.weight.detach().cpu().contiguous()
            b = conv.bias.detach().cpu().contiguous()
            out_c, in_c, kh, kw = w.shape
            assert kh == 3 and kw == 3
            f.write(struct.pack("<II", out_c, in_c))
            f.write(w.numpy().astype("<f4").tobytes())
            f.write(b.numpy().astype("<f4").tobytes())
