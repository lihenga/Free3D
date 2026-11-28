"""Sparse U-Net widths follow network.pdf: 32, 64, 128, 256, 512."""

import torch
from torch import nn

from free3d.sparse import SparseConv, SparseDown, SparseGrid, SparseUp


class InvertedResidual(nn.Module):
    def __init__(self, channels, expansion=4, layer_scale=1e-6, backend="torch"):
        super().__init__()
        self.depthwise = SparseConv(channels, channels, 7, depthwise=True, backend=backend)
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Linear(channels, channels * expansion)
        self.activation = nn.GELU()
        self.project = nn.Linear(channels * expansion, channels)
        self.gamma = nn.Parameter(torch.full((channels,), float(layer_scale)))

    def forward(self, x, grid):
        residual = self.project(self.activation(self.expand(self.norm(self.depthwise(x, grid)))))
        return x + (residual * self.gamma).to(x.dtype)


class Residual(nn.Module):
    def __init__(self, channels, backend="torch", **kwargs):
        super().__init__()
        self.norm1 = nn.BatchNorm1d(channels, eps=1e-4, momentum=0.1)
        self.norm2 = nn.BatchNorm1d(channels, eps=1e-4, momentum=0.1)
        self.conv1 = SparseConv(channels, channels, backend=backend)
        self.conv2 = SparseConv(channels, channels, backend=backend)

    def forward(self, x, grid):
        y = self.conv1(self.norm1(x).relu(), grid)
        return x + self.conv2(self.norm2(y).relu(), grid)


class Stage(nn.Module):
    def __init__(self, channels, reps, ir, **kwargs):
        super().__init__()
        block = InvertedResidual if ir else Residual
        self.blocks = nn.ModuleList([block(channels, **kwargs) for _ in range(reps)])

    def forward(self, x, grid):
        for block in self.blocks:
            x = block(x, grid)
        return x


class SparseEncoder(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256, 512), block_reps=2, ir=True,
                 expansion=4, layer_scale=1e-6, backend="torch"):
        super().__init__()
        if not channels or any(c <= 0 for c in channels) or block_reps < 1:
            raise ValueError("Encoder widths and block_reps must be positive")
        self.output_channels = channels[0]
        self.stem = SparseConv(6, channels[0], backend=backend)
        block_args = dict(expansion=expansion, layer_scale=layer_scale, backend=backend)
        self.encoder = nn.ModuleList([Stage(c, block_reps, ir, **block_args) for c in channels])
        self.down = nn.ModuleList([SparseDown(a, b) for a, b in zip(channels, channels[1:])])
        self.up = nn.ModuleList([SparseUp(b, a) for a, b in zip(channels, channels[1:])])
        self.skip_projection = nn.ModuleList([nn.Linear(2 * c, c, bias=False) for c in channels[:-1]])
        self.decoder = nn.ModuleList([Stage(c, block_reps, ir, **block_args) for c in channels[:-1]])
        self.output_norm = nn.LayerNorm(channels[0])

    def forward(self, coords, features):
        grid = SparseGrid(coords)
        x = self.stem(features, grid)
        skips = []
        for level, stage in enumerate(self.encoder):
            x = stage(x, grid)
            if level < len(self.down):
                skips.append((x, grid))
                x, grid = self.down[level](x, grid)
        for level in reversed(range(len(self.up))):
            skip, grid = skips[level]
            x = self.up[level](x, grid)
            x = self.skip_projection[level](torch.cat([skip, x], -1))
            x = self.decoder[level](x, grid)
        return self.output_norm(x).relu()
