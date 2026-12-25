"""Estimate the normal scale of a linked assembly by undoing random rescaling."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def separation(rows):
    return np.linalg.norm(rows[..., 0, :2] - rows[..., 1, :2], axis=-1)


def fences(sample):
    q1, q3 = np.percentile(sample, [25, 75])
    return np.array(
        [min(sample.min(), q1 - 3 * (q3 - q1)), max(sample.max(), q3 + 3 * (q3 - q1))]
    )


@dataclass
class SpanScale:
    net: nn.Module
    center: float
    scale: float
    limits: np.ndarray
    raw: np.ndarray
    threshold: float

    @classmethod
    def learn(cls, train, val, seed):
        low = np.quantile(train[:, -2, 2], 0.1)
        high = np.quantile(train[:, -1, 2], 0.9)
        if train.shape[1] != 3 or low <= high:
            return None
        threshold = float((low + high) / 2)

        def distances(rows):
            return separation(rows[(rows[:, :, 2] >= threshold).sum(1) == 2])

        d = distances(train)
        held = distances(val)
        if not len(d) or not len(held) or min(d.min(), held.min()) <= 0:
            return None
        center = float(np.median(np.log(d)))
        scale = float(np.log(d).std().clip(0.001))
        x = torch.tensor((np.log(d) - center) / scale, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(1, 16),
                nn.Tanh(),
                nn.Linear(16, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(300):
                clean = x[torch.randint(len(x), (256, 1))]
                changed = clean + torch.randn_like(clean) * 2
                loss = (net(changed) - clean).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        normal = np.r_[d, held]
        model = cls(net.eval(), center, scale, np.zeros(2), fences(normal), threshold)
        model.limits = fences(model.residual(normal))
        return model

    @torch.no_grad()
    def residual(self, distance):
        x = (np.log(np.maximum(distance, 1e-6)) - self.center) / self.scale
        return x - self.net(
            torch.tensor(x, dtype=torch.float32).reshape(-1, 1)
        ).numpy().reshape(x.shape)

    def alarm(self, row, *, raw=False):
        count = int((row[:, 2] >= self.threshold).sum())
        if count == 0:
            return "absent"
        if count != 2:
            return None
        d = separation(row)
        value, limits = (d, self.raw) if raw else (self.residual(d), self.limits)
        if not limits[0] <= value <= limits[1]:
            return "scale"
        return None
