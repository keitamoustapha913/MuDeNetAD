"""Learn local position corrections from displaced views of healthy parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_sets
from .length_alignment import coordinates, crop
from .length_completion import groups


def examples(data, inventory, repeats=32, *, seed=42):
    images, rows, sizes, _, _, span = data
    rng = np.random.default_rng(seed)
    samples, targets = [], []
    for im, contours in zip(images, rows, strict=True):
        items = groups(contours, sizes)
        if tuple(sorted(k for k, _ in items)) != inventory:
            continue
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for k, ids in items:
            r = np.repeat(contours[ids], 2, axis=0)
            r[1::2, 4] += np.pi
            origin, axis = coordinates(r)
            patches = crop(gray, origin, axis, sizes.min())
            width = patches[:, [4, 5, 11, 12], 5:9].mean((1, 2))
            forward = width > width[np.arange(len(width)) ^ 1]
            if not forward.any():
                continue
            unit = np.median(axis[forward], axis=0)
            if np.linalg.norm(unit) < 0.5:
                continue
            unit /= np.linalg.norm(unit)
            center = np.median(r[:, 2:4], axis=0)
            start = center - unit * sizes[k] / 2
            angle = np.arctan2(unit[1], unit[0]) + rng.normal(
                0, span / sizes[k] * 0.22, repeats
            )
            axes = np.stack([np.cos(angle), np.sin(angle)], 1)
            sides = axes[:, ::-1] * [1, -1]
            delta = rng.normal(0, 0.22, (repeats, 2))
            origins = start - span * (delta[:, :1] * axes + delta[:, 1:] * sides)
            samples.append(crop(gray, origins, axes, sizes.min()))
            targets.append(
                np.column_stack([delta, (sides @ unit) * sizes.min() / span])
            )
    if not samples:
        return None
    return (
        torch.tensor(np.concatenate(samples), dtype=torch.float32)[:, None] / 128 - 1,
        torch.tensor(np.concatenate(targets), dtype=torch.float32),
    )


@torch.random.fork_rng(devices=[])
def fit(samples, seed, steps=400):
    torch.manual_seed(seed)
    x, y = samples
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 5 * 15, 64),
        nn.SiLU(),
        nn.Linear(64, 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        ids = torch.randint(len(x), (64,))
        loss = nn.functional.smooth_l1_loss(net(x[ids]), y[ids], beta=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Offset:
    def __init__(self, models, span):
        self.models = models
        self.span = span

    @torch.no_grad()
    def estimate(self, samples):
        return torch.stack([model(samples) for model in self.models]).mean(0)

    def correct(self, row):
        if not row:
            return row
        x = (
            torch.tensor(np.stack([q[4] for q in row]), dtype=torch.float32)[:, None]
            / 128
            - 1
        )
        # The auxiliary targets teach invariance to tilt and sideways drift.
        # Apply only the along-axis correction to preserve the estimated angle.
        offsets = self.estimate(x)[:, 0].numpy()
        return [
            (k, score, origin + self.span * u * axis, axis, patch)
            for (k, score, origin, axis, patch), u in zip(row, offsets, strict=True)
        ]

    @classmethod
    def learn(cls, data, inventory, valid, seeds):
        train = examples(data, inventory)
        if train is None:
            return None
        rows = [extent_sets.proposals(im, min_ratio=1.65) for im in valid]
        held = examples((valid, rows, *data[2:]), inventory, seed=7)
        if held is None:
            return None
        model = cls([fit(train, s) for s in seeds], data[-1])
        x, y = held
        if not improves(model.estimate(x), y):
            return None
        return model


def improves(prediction, target):
    return bool(
        (prediction[:, 0] - target[:, 0]).abs().mean() < target[:, 0].abs().mean()
    )
