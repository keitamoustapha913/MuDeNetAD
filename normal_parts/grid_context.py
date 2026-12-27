"""Predict local color and texture from disjoint sets of visible image cells."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

SIZE = 16


def describe(image, size=SIZE):
    small = cv.resize(image, (size * 6, size * 6), interpolation=cv.INTER_AREA).astype(
        "f"
    )
    pixels = small.reshape(size, 6, size, 6, 3)
    return np.concatenate([pixels.mean((1, 3)), pixels.std((1, 3))], axis=2)


def split():
    y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    return ((x // 2 + y // 2) % 2).bool()


@dataclass
class GridContext:
    center: torch.Tensor
    scale: torch.Tensor
    net: nn.Module
    norm: torch.Tensor
    limit: torch.Tensor
    independent_limit: torch.Tensor | None = None

    @classmethod
    def learn(cls, train, val, seed, steps=400):
        torch.manual_seed(seed)
        x = torch.from_numpy(train)
        center = x.mean(0)
        scale = x.std(0).clamp_min(3)
        z = (x - center) / scale
        network = nn.Sequential(
            nn.Linear(z[0].numel(), 96), nn.SiLU(), nn.Linear(96, z[0].numel())
        )
        opt = torch.optim.AdamW(network.parameters(), lr=0.003)
        pattern = split()
        for _ in range(steps):
            batch = z[torch.randint(len(z), (32,))]
            hidden = pattern[None] != torch.randint(2, (32, 1, 1)).bool()
            visible = batch.masked_fill(hidden[..., None], 0)
            pred = network(nn.functional.dropout(visible.flatten(1), 0.2)).view_as(
                batch
            )
            loss = ((pred - batch).square() * hidden[..., None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model = cls(center, scale, network.eval(), None, None)
        held = model.residuals(torch.from_numpy(val))
        model.norm = held.square().mean(1).sqrt().clamp_min(0.2)
        model.limit = model.fields(torch.from_numpy(val)).flatten(1).amax(1)
        model.independent_limit = calibrate(held)
        return model

    @torch.no_grad()
    def residuals(self, x):
        z = (x - self.center) / self.scale
        pattern = split()
        pred = torch.empty_like(z)
        for hidden in [pattern, ~pattern]:
            visible = z.masked_fill(hidden[None, :, :, None], 0)
            pred[:, hidden] = self.net(visible.flatten(1)).view_as(z)[:, hidden]
        return torch.stack([z, z - pred])

    def fields(self, x):
        return (self.residuals(x) / self.norm[:, None]).square().mean(-1)


def calibrate(held):
    """Exclude each calibration image from its own residual scale."""
    n = held.shape[1]
    if n < 2:
        raise ValueError("Need at least two validation images")
    squared = held.double().square()
    other = (squared.sum(1, keepdim=True) - squared) / (n - 1)
    return (squared / other.clamp_min(0.04)).mean(-1).flatten(1).amax(1).float()
