"""Differentiable sparse operators, including genuine channel-wise convolution.

The torch backend is a correctness reference for CPU, CUDA and HIP. It never
materializes a dense scene grid. Optional spconv accelerates the full-channel
convolutions on CUDA; depthwise convolution retains the exact reference path.
"""

from itertools import product
import math

import numpy as np
import torch
from torch import nn


class SparseGrid:
    def __init__(self, coords):
        self.coords = coords.long()
        self.maps = {}
        self.coarse = None

    def neighbors(self, kernel_size):
        if kernel_size in self.maps:
            return self.maps[kernel_size]
        # Build integer index maps once per resolution and forward pass. Only
        # indices cross the CPU boundary; feature gradients stay on the device.
        xyz = self.coords.detach().cpu().numpy().astype(np.int64)
        radius = kernel_size // 2
        extents = xyz.max(0) + 2 * radius + 1
        if math.prod(int(v) for v in extents) >= np.iinfo(np.int64).max:
            raise ValueError("Sparse coordinate extent exceeds int64 hash range")

        def encode(a):
            return (a[:, 0] * extents[1] + a[:, 1]) * extents[2] + a[:, 2]

        keys = encode(xyz + radius)
        order = np.argsort(keys)
        sorted_keys = keys[order]
        maps = []
        for delta in product(range(-radius, radius + 1), repeat=3):
            neighbor = xyz + np.array(delta) + radius
            inside = ((neighbor >= 0) & (neighbor < extents)).all(1)
            positions = np.searchsorted(sorted_keys, encode(neighbor))
            safe = np.minimum(positions, len(keys) - 1)
            found = inside & (positions < len(keys)) & (sorted_keys[safe] == encode(neighbor))
            dst = np.flatnonzero(found)
            src = order[safe[found]]
            maps.append((torch.as_tensor(src, device=self.coords.device),
                         torch.as_tensor(dst, device=self.coords.device)))
        self.maps[kernel_size] = maps
        return maps

    def downsample(self):
        if self.coarse is None:
            coords, parent = torch.unique(self.coords // 2, dim=0, return_inverse=True)
            parity = self.coords.remainder(2)
            kernel = parity[:, 0] * 4 + parity[:, 1] * 2 + parity[:, 2]
            self.coarse = SparseGrid(coords), parent, kernel
        return self.coarse


class SparseConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, depthwise=False, backend="torch"):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.depthwise = depthwise
        if depthwise and in_channels != out_channels:
            raise ValueError("Depthwise convolution must preserve channel width")
        if backend not in ("torch", "spconv"):
            raise ValueError(f"Unknown sparse backend: {backend}")
        self.fast = None
        if backend == "spconv" and not depthwise:
            import spconv.pytorch as spconv
            self.fast = spconv.SubMConv3d(in_channels, out_channels, kernel_size,
                                         padding=kernel_size // 2, bias=False)
            self.register_parameter("weight", None)
        else:
            shape = (kernel_size ** 3, in_channels) if depthwise else (kernel_size ** 3, in_channels, out_channels)
            self.weight = nn.Parameter(torch.empty(shape))
            bound = 1 / math.sqrt(kernel_size ** 3 * (1 if depthwise else in_channels))
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, features, grid):
        if self.fast is not None:
            import spconv.pytorch as spconv
            if features.device.type != "cuda" or torch.version.hip is not None:
                raise RuntimeError("spconv backend requires NVIDIA CUDA; select backend=torch on CPU/HIP")
            indices = torch.cat([grid.coords.new_zeros((len(grid.coords), 1)), grid.coords], 1).int()
            spatial_shape = (grid.coords.max(0).values + 1).clamp_min(32).tolist()
            sparse = spconv.SparseConvTensor(features, indices, spatial_shape, 1)
            result = self.fast(sparse)
            # Submanifold convolution keeps the occupied sites and their order.
            return result.features
        weight = self.weight.to(features.dtype)
        output = features.new_zeros((len(grid.coords), self.out_channels))
        for k, (src, dst) in enumerate(grid.neighbors(self.kernel_size)):
            if src.numel():
                values = features[src] * weight[k] if self.depthwise else features[src] @ weight[k]
                output.index_add_(0, dst, values.to(output.dtype))
        return output


class SparseDown(nn.Module):
    """Kernel-2 stride-2 sparse convolution; records the exact inverse map."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(8, in_channels, out_channels))
        nn.init.uniform_(self.weight, -1 / math.sqrt(8 * in_channels), 1 / math.sqrt(8 * in_channels))

    def forward(self, features, grid):
        coarse, parent, kernel = grid.downsample()
        out = features.new_zeros((len(coarse.coords), self.weight.shape[-1]))
        for k in range(8):
            ids = torch.where(kernel == k)[0]
            values = features[ids] @ self.weight[k].to(features.dtype)
            out.index_add_(0, parent[ids], values.to(out.dtype))
        return out, coarse


class SparseUp(nn.Module):
    """Learned inverse sparse convolution returning only original fine sites."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(8, in_channels, out_channels))
        nn.init.uniform_(self.weight, -1 / math.sqrt(8 * in_channels), 1 / math.sqrt(8 * in_channels))

    def forward(self, features, fine_grid):
        _, parent, kernel = fine_grid.downsample()
        out = features.new_zeros((len(fine_grid.coords), self.weight.shape[-1]))
        for k in range(8):
            ids = torch.where(kernel == k)[0]
            values = features[parent[ids]] @ self.weight[k].to(features.dtype)
            out = out.index_copy(0, ids, values.to(out.dtype))
        return out
