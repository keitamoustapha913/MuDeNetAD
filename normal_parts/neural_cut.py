"""Estimate a moving material boundary by learning to classify its two sides."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .conflict_pixels import ordered
from .context_boundary import profile
from .context_views import observe


def cut(logits):
    """Maximum likelihood split when the second material follows the first."""
    return np.argmin(np.pad(np.cumsum(logits, axis=-1), ((0, 0), (1, 0))), axis=1)


def examples(values, radius):
    center = 2 * radius
    delta = np.arange(values.shape[1]) - center
    select = (abs(delta) >= radius // 6) & (abs(delta) < radius // 2)
    x = values[:, select].reshape(-1, 3)
    y = np.tile(delta[select] > 0, len(values))
    return torch.tensor(x, dtype=torch.float32) / 127.5 - 1, torch.tensor(
        y, dtype=torch.float32
    )


@dataclass
class NeuralCut:
    net: nn.Module
    start: int
    anchor: int
    tolerance: int
    accuracy: float

    @classmethod
    def learn(cls, model, train, val, rows, seed, *, shuffle=False):
        boundary = model.boundary
        r = boundary.radius
        start = boundary.position - 2 * r

        def profiles(images, coords):
            return np.stack(
                [
                    profile(im, row[:-1, :2], boundary.axis, r)[0][
                        start : start + 4 * r
                    ]
                    for im, row in zip(images, coords, strict=True)
                ]
            )

        a = profiles(train, rows["train"])
        b = profiles(val, rows["val"])
        x, y = examples(a, r)
        u, v = examples(b, r)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(3, 24),
                nn.SiLU(),
                nn.Linear(24, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            if shuffle:
                y = y[torch.randperm(len(y))]
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(400):
                i = torch.randint(len(y), (512,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[i])[:, 0], y[i]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            accuracy = float(((net(u)[:, 0] > 0) == v.bool()).float().mean())
        result = cls(net.eval(), start, 0, 0, accuracy)
        positions = result.locate(np.concatenate((a, b)))
        result.anchor = int(np.median(positions))
        result.tolerance = int(np.ptp(positions))
        return result

    @torch.no_grad()
    def locate(self, values):
        logits = self.net(torch.tensor(values, dtype=torch.float32) / 127.5 - 1)[..., 0]
        return self.start + cut(logits.numpy())

    def mask(self, model, image, row):
        b = model.boundary
        if self.tolerance >= b.radius or (row[:-1, 2] < model.pattern.visibility).any():
            return None
        points = ordered(model.field.centers, row[:-1, :2])
        values, center = profile(image, points, b.axis, b.radius)
        pos = self.locate(values[None, self.start : self.start + 4 * b.radius])[0]
        if (
            abs(pos - self.anchor) <= self.tolerance
            or abs(pos - b.position) >= 2 * b.radius
        ):
            return None
        hist = observe(image, points, b.radius)[1]
        if (
            cdist(hist[None], model.context.observations).min()
            > 2 * model.context.limit
        ):
            return None
        lo, hi = sorted([pos, self.anchor])
        y, x = np.ogrid[: image.shape[0], : image.shape[1]]
        long, short = (y, x) if b.axis else (x, y)
        return (long >= lo) & (long < hi) & (abs(short - center) <= b.width[long])


def proposals(model, nets, image, row):
    options = model.proposals(image, row)
    masks = {
        k: options[k]
        for k in ("paired", "visible", "band", "registered")
        if k in options
    }
    for key, net in nets.items():
        band = net.mask(model, image, row)
        if band is not None and band.any():
            masks[key] = band
    return masks


def select(options, mode):
    """Hold the earlier role decisions fixed when comparing boundary models."""
    stages = {
        "before": (),
        "paired": ("paired",),
        "pattern": ("visible", "paired"),
        "projected": ("band", "visible", "paired"),
        "registered": ("registered", "band", "visible", "paired"),
        "neural": ("registered", "learned", "visible", "paired"),
        "control": ("registered", "shuffle", "visible", "paired"),
        "agreement": ("registered", "band", "visible", "paired")
        if "learned" in options
        else ("registered", "visible", "paired"),
    }
    return next((k for k in stages[mode] if k in options), None)
