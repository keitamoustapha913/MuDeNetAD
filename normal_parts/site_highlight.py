"""Learn a surface warning from synthetic highlights on healthy patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def tiles(image, support):
    x, y, w, h = cv.boundingRect(support.region.astype("B"))
    sub = image[y : y + h, x : x + w]
    if min(w, h) < 25:
        return np.empty((0, 25, 25), "B"), np.empty((0, 2), int)
    visible = support.region[y : y + h, x : x + w] & (sub.min(2) > support.cut)
    distance = cv.distanceTransform(np.pad(visible.astype("B"), 1), cv.DIST_L2, 5)
    j, i = np.where(distance[1:-1:8, 1:-1:8] > 16)
    j *= 8
    i *= 8
    gray = cv.cvtColor(sub, cv.COLOR_BGR2GRAY)
    patches = np.lib.stride_tricks.sliding_window_view(gray, (25, 25))
    return patches[j - 12, i - 12], np.column_stack([j + y, i + x])


def brighten(x):
    def draw(low, high):
        return torch.empty(len(x), 1, 1).uniform_(low, high)

    i, j = torch.meshgrid(torch.arange(-12, 13), torch.arange(-12, 13), indexing="ij")
    phi = draw(0, np.pi)
    d = i * phi.cos() + j * phi.sin()
    u = j * phi.cos() - i * phi.sin()
    z = (d - draw(-7, 7) - draw(-0.035, 0.035) * u.square()) / draw(0.5, 3)
    alpha = torch.exp(-0.5 * (z.square() + (u / draw(5, 25)).square()))
    return (x + alpha * draw(6, 35)).clamp(0, 255).round()


def residual(x):
    x = x[:, None]
    return (x - nn.functional.avg_pool2d(x, 9, 1, 4, count_include_pad=False)) / 5


def fit(data, seed, steps=600):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5),
            nn.SiLU(),
            nn.Conv2d(8, 8, 3, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 8, 3),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        x = torch.from_numpy(data)
        for _ in range(steps):
            clean = x[torch.randint(len(x), (32,))].float()
            logits = net(residual(torch.cat([clean, brighten(clean)]))).flatten()
            loss = nn.functional.softplus(torch.cat([logits[:32], -logits[32:]])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def scores(net, patches):
    if not len(patches):
        return np.empty(0)
    return np.concatenate(
        [
            net(residual(batch.float())).flatten().numpy()
            for batch in torch.from_numpy(patches).split(512)
        ]
    )


def strongest(values, points):
    if len(values) < 3:
        return -np.inf, None
    return float(np.sort(values)[-3:].mean()), tuple(points[values.argmax()])


@dataclass
class Highlight:
    net: nn.Module
    limit: float

    @classmethod
    def learn(cls, train, validation, surface, seed):
        if not len(train) or not len(validation):
            return None
        bank = [tiles(image, surface) for image in train]
        data = np.concatenate([a for a, _ in bank])
        if not len(data):
            return None
        net = fit(data, seed)
        bank.extend(tiles(image, surface) for image in validation)
        limit = max(strongest(scores(net, a), p)[0] for a, p in bank)
        return cls(net, limit) if np.isfinite(limit) else None

    def peak(self, image, surface):
        patches, points = tiles(image, surface)
        return strongest(scores(self.net, patches), points)
