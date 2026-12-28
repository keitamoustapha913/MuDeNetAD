"""Predict erased rows from the complete color support of a paired part."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .constellation import chroma


def sample(side, bounds, cut):
    """Preserve narrow remnants that would disappear during morphological opening."""
    top, bottom, left, right = bounds
    support = (chroma(side[top:bottom, left:right]) > cut).astype("f")
    return cv.resize(support, (24, 64), interpolation=cv.INTER_AREA)


def corrupt(clean):
    """Erase random rectangles before computing any per-row features."""
    count, height, width = clean.shape
    length = torch.randint(2, height // 2 + 1, (count, 1))
    start = torch.floor((height + 1 - length) * torch.rand((count, 1)))
    row = torch.arange(height)
    target = (row >= start) & (row < start + length)
    left = torch.randint(0, round(width * 0.7) + 1, (count, 1, 1))
    erased = target[:, :, None] & (torch.arange(width) >= left)
    return clean.masked_fill(erased, 0), target


def shear(clean):
    """Shift rows around the center to vary pose without wrapping edge pixels."""
    count, height, width = clean.shape
    shift = (
        torch.linspace(-1, 1, height)[None, :]
        * (torch.rand(count, 1) - 0.5)
        * width
        / 2
    )
    column = torch.arange(width) - shift.round().long()[:, :, None]
    return clean.gather(2, column.clamp(0, width - 1)).masked_fill(
        (column < 0) | (column >= width), 0
    )


def obscure(damaged, target):
    """Cover part of the removed area without changing the underlying target."""
    count, height, width = damaged.shape
    rows = torch.arange(height)[None, :]
    middle = (target.float() * rows).sum(1, keepdim=True) / target.sum(1, keepdim=True)
    strip = (rows - middle).abs() < torch.rand(count, 1) * height * (6 / 64)
    start = torch.randint(width // 2, width, (count, 1, 1))
    covered = (torch.arange(width) >= start) & strip[:, :, None]
    return damaged.masked_fill(covered, 1)


def predict(samples, n, seed, steps=180, augment=False, occlude=False):
    """Use only the first n intact training parts to learn a row classifier."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(np.asarray(samples), dtype=torch.float32)
        # Wider context lets the classifier use both sides of an occlusion.
        d1, d2 = (3, 5) if occlude else (1, 1)
        net = nn.Sequential(
            nn.Conv1d(x.shape[2], 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, dilation=d1, padding=2 * d1),
            nn.SiLU(),
            nn.Conv1d(16, 1, 3, dilation=d2, padding=d2),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            intact = x[torch.randint(n, (64,))]
            damaged, target = corrupt(shear(intact) if augment else intact)
            if occlude:
                damaged = obscure(damaged, target)
            logits = net(damaged.transpose(1, 2))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return net(x.transpose(1, 2))[:, 0].numpy()
