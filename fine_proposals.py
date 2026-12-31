"""Rank regions of positive fine predictions using healthy and simulated scenes."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fine_context import corrupt


def proposals(field, image, reference, spread):
    n, ids, stats, _ = cv.connectedComponentsWithStats(np.uint8(field > 0))
    area = stats[1:, cv.CC_STAT_AREA].astype("f")
    if n == 1:
        return ids, np.empty((0, 11), "f")
    mask = ids > 0
    index = ids[mask] - 1

    def mean(x):
        return np.bincount(index, weights=x, minlength=n - 1) / area

    def highest(x):
        values = np.full(n - 1, -np.inf, "f")
        np.maximum.at(values, index, x)
        return values

    scores = field[mask]
    rgb = image[mask].astype("f") / 255
    dist = np.abs(rgb - reference[mask])
    z = (dist / spread[mask]).mean(1)
    w, h = stats[1:, 2:4].T
    features = np.column_stack(
        [
            highest(scores),
            np.log1p(area),
            mean(scores),
            mean(scores**2) ** 0.5,
            area / (w * h),
            np.minimum(w, h) / np.maximum(w, h),
            mean(spread[mask].mean(1)),
            mean(dist.mean(1)),
            mean(z),
            highest(z),
            mean(rgb.max(1) - rgb.min(1)),
        ]
    )
    return ids, features.astype("f")


def simulate(data, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(data).permute(0, 3, 1, 2).float() / 255
        y = x
        for _ in range(4):
            y, _ = corrupt(y)
        altered = y.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
    return altered, (np.abs(altered.astype("f") - data).max(-1) > 10)


class RegionRanker(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0, unbiased=False).clamp_min(0.01))
        self.net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-6, 6)).flatten()

    @classmethod
    def fit(cls, features, labels, seed, steps=300):
        x = torch.as_tensor(features, dtype=torch.float32)
        y = torch.as_tensor(labels, dtype=torch.float32)
        if not (y == 0).any() or not (y == 1).any():
            raise ValueError("Both positive and negative training proposals required")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(x)
            opt = torch.optim.AdamW(model.parameters(), lr=0.005)
            groups = [torch.where(y == k)[0] for k in (0, 1)]
            for _ in range(steps):
                i = torch.cat([g[torch.randint(len(g), (64,))] for g in groups])
                loss = F.binary_cross_entropy_with_logits(model(x[i]), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def scores(self, features):
        return {
            "peak": features[:, 0],
            "mass": features[:, 2] * np.expm1(features[:, 1]),
            "learned": self(torch.from_numpy(features)).numpy(),
        }


def training_rows(model, train, seed):
    subset = train[np.random.default_rng(seed).permutation(len(train))[:128]]
    altered, truth = simulate(subset, seed)
    x, y = [], []
    reference = model.reference.permute(1, 2, 0).numpy()
    spread = model.spread.permute(1, 2, 0).numpy()
    for images, masks in [(subset, np.zeros_like(truth)), (altered, truth)]:
        for image, field, mask in zip(images, model.fields(images), masks, strict=True):
            ids, features = proposals(field, image, reference, spread)
            support = np.bincount(ids[mask], minlength=len(features) + 1)[1:]
            total = np.bincount(ids.ravel(), minlength=len(features) + 1)[1:]
            x.append(features)
            y.append(support * 2 >= total)
    return np.concatenate(x), np.concatenate(y)
