"""Decode coherent changes from a grid of healthy reconstruction errors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_spectral_context
from .grid_context import describe


def examples(healthy, seed, copies=8):
    """Raise residuals over random rectangles. Keep unedited examples as controls."""
    rng = np.random.default_rng(seed)
    n, h, w = healthy.shape
    x = np.tile(healthy, (copies, 1, 1))
    y = np.zeros_like(x)
    for i in range(n, len(x)):
        a, b = rng.integers(1, [h // 2 + 1, w // 2 + 1])
        r, c = rng.integers([h - a + 1, w - b + 1])
        y[i, r : r + a, c : c + b] = 1
    # Positive multipliers from barely noticeable to an eightfold change.
    scale = np.exp(rng.uniform(0, np.log(8), (len(x), 1, 1)))
    return np.log1p(x * (1 + (scale - 1) * y)).astype("f"), y.astype("f")


def fit(groups, seed, *, spatial=True, steps=450):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batches = [examples(g, seed + i) for i, g in enumerate(groups)]
        x, y = [
            torch.from_numpy(np.concatenate(col))[:, None]
            for col in zip(*batches, strict=True)
        ]
        size = 3 if spatial else 1
        net = nn.Sequential(
            nn.Conv2d(1, 12, size, padding=size // 2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(12, 12, size, padding=size // 2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(12, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
        for _ in range(steps):
            i = torch.randint(len(x), (24,))
            error = loss(net(x[i]), y[i])
            opt.zero_grad()
            error.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def decode(model, scores):
    raw = torch.from_numpy(np.log1p(scores).astype("f"))[:, None]
    return model(raw)[:, 0].numpy()


def limits(val, transform):
    """Learn a mask threshold on edited validation grids, keeping image alarms fixed."""
    log_scores, truth = examples(val, 128)
    scores = transform(np.expm1(log_scores))
    alarm = np.quantile(transform(val).max((1, 2)), 0.95)
    active = (scores.max((1, 2)) > alarm) & truth.any((1, 2))
    if not active.any():
        return alarm, alarm
    candidates = np.unique(np.r_[np.quantile(scores, np.linspace(0, 1, 101)), alarm])
    selected, target = scores[active], truth[active]

    def quality(cut):
        mask = selected > cut
        return np.mean(
            2 * (mask * target).sum((1, 2)) / (mask.sum((1, 2)) + target.sum((1, 2)))
        )

    return alarm, max(candidates[candidates <= alarm], key=quality)


def masks(fields, alarm, outline):
    if outline > alarm:
        raise ValueError("An outline cannot suppress the alarm pixel")
    return (fields > outline) & (fields.max((1, 2), keepdims=True) > alarm)


@dataclass
class SharedMask:
    context: nn.Module
    decoder: nn.Module

    @classmethod
    def learn(cls, groups, seed):
        """Learn shared weights from healthy training grids without using validation."""
        patterns, residuals = [], []
        for images in groups:
            query = images[::5]
            bank = images[np.arange(len(images)) % 5 != 0]
            model = site_spectral_context.Context.learn(bank)
            patterns.append(model.examples(query))
            residuals.append(model.score(query, model.analytic(0.25)))
        return cls(site_spectral_context.fit(patterns, seed), fit(residuals, seed))

    def adapt(self, train, val):
        """Fit healthy target statistics, keeping the shared networks frozen."""
        model = site_spectral_context.Context.learn(train)
        gains = model.gains(self.context)
        scores = model.score(val, gains)
        alarm, outline = limits(scores, lambda x: decode(self.decoder, x))
        return Detector(model, gains, self.decoder, alarm, outline)


@dataclass
class Detector:
    model: site_spectral_context.Context
    gains: np.ndarray
    decoder: nn.Module
    alarm: float
    outline: float

    def fields(self, grids):
        return decode(self.decoder, self.model.score(grids, self.gains))

    def predict(self, image):
        grid = describe(image, self.model.center.shape[0])
        decision = masks(self.fields(grid[None]), self.alarm, self.outline)[0]
        return (
            cv.resize(
                decision.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
