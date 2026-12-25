"""Learn a shared pixel measurement with predictable totals under motion."""

import itertools

import cv2 as cv
import numpy as np
import torch
from torch import nn


def reduce_image(image):
    return cv.resize(image, (96, 96), interpolation=cv.INTER_AREA)


def amount(data):
    return data.sum((1, 2))


class MaterialBalance(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x.float() / 64 - 1).squeeze(-1)

    @classmethod
    def learn(cls, train, seed, steps=400, shuffle=False):
        torch.manual_seed(seed)
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        data = torch.as_tensor(train)
        # Compare actual variance of total mass to the independent-pixel null.
        for step in range(steps):
            batch = data[torch.randint(len(data), (12,))]
            first = torch.randint(1, batch.shape[2], (12, 1, 1))
            if shuffle:
                batch = torch.where(
                    (torch.arange(batch.shape[2]) < first)[..., None],
                    batch,
                    batch.roll(1, 0),
                )
            value = model(batch)
            variance = value.var(0).sum()
            ratio = amount(value).var() / (variance + 1e-4)
            loss = (ratio + 1).log() - 0.5 * (
                variance / value.shape[1] ** 2 + 1e-5
            ).log()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def response(self, images):
        return torch.cat([self(x) for x in torch.as_tensor(images).split(24)]).numpy()


def boundaries(train, axis, *, consolidate=False):
    """Seek cuts on which each side has predictable mass despite moving pixels."""
    profile = train.sum(axis)
    left = profile.cumsum(1)
    right = left[:, -1:] - left
    variance = train.var(0).sum(axis - 1).cumsum()
    total = variance[-1]
    if total <= 1e-6:
        return []
    cost = (left.var(0) + right.var(0)) / total
    minimum = total / len(cost)
    candidates = [
        i + 1
        for i in range(1, len(cost) - 1)
        if minimum < variance[i] < total - minimum
        and cost[i] < 1
        and cost[i] < cost[i - 1]
        and cost[i] <= cost[i + 1]
    ]

    if not consolidate:
        return candidates
    # More than one minimum can occur inside the same inactive separator.
    runs = np.cumsum(cost >= 1)
    groups = {}
    for cut in candidates:
        groups.setdefault(runs[cut - 1], []).append(cut)
    return [round(float(np.median(cuts))) for cuts in groups.values()]


def rectangles(shape, rows, cols):
    ys = [0, *rows, shape[0]]
    xs = [0, *cols, shape[1]]
    return [
        (y, Y, x, X)
        for y, Y in itertools.pairwise(ys)
        for x, X in itertools.pairwise(xs)
    ]


def measure(data, boxes):
    return np.stack([data[:, y:Y, x:X].sum((1, 2)) for y, Y, x, X in boxes], 1)


def scores(train, val, test, boxes):
    a, b, c = [measure(z, boxes) for z in (train, val, test)]
    center = a.mean(0)
    scale = np.maximum(a.std(0), 0.001)
    limit = np.max(np.abs(b - center) / scale)
    return (c - center) / scale, float(limit)


def project(boxes, active, shape, grid):
    out = np.zeros(grid, "uint8")
    for (y, Y, x, X), flag in zip(boxes, active, strict=True):
        if flag:
            out[y:Y, x:X] = 1
    return cv.resize(out, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
