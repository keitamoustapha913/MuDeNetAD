"""Learn local continuity from interrupted and displaced normal profiles."""

import numpy as np
import torch
from torch import nn


def profile(mask):
    y, x = np.nonzero(mask)
    count = np.bincount(x, minlength=mask.shape[1])
    if not len(x):
        return None
    center = np.bincount(x, weights=y, minlength=len(count)) / count.clip(1)
    valid = np.flatnonzero(count)
    center = np.interp(np.arange(len(count)), valid, center[valid])
    return np.stack([count, center])


class ContinuityNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 1, 5, padding=2),
        )

    def forward(self, p):
        height, center = p.unbind(1)
        slope = torch.diff(center, prepend=center[:, :1])
        x = torch.stack([height / self.width - 1, slope.abs() / self.width], 1)
        return self.net(x)[:, 0]

    @classmethod
    def fit(cls, train, validation, width, seed):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = cls(width)
        examples = [profile(v.middle) for v in train]
        length = min(96, min(a.shape[1] for a in examples))
        if length < 32:
            return None
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(250):
            batch = []
            target = np.zeros((32, length), "f")
            for i, j in enumerate(rng.integers(len(examples), size=len(target))):
                p = examples[j]
                start = rng.integers(p.shape[1] - length + 1)
                patch = p[:, start : start + length].copy()
                mid = rng.integers(length // 4, 3 * length // 4)
                if i % 3 == 0:
                    n = rng.integers(1, length // 2)
                    left = mid - n // 2
                    patch[0, left : left + n] = 0
                    target[i, left : left + n] = 1
                elif i % 3 == 1:
                    patch[1, mid:] += rng.choice([-1, 1]) * rng.uniform(0.4, 2) * width
                    target[i, mid - 2 : mid + 3] = 1
                batch.append(patch)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(torch.tensor(np.array(batch), dtype=torch.float32)),
                torch.from_numpy(target),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        net.limit = max(
            0.0,
            max(net.response(profile(o.middle)).max() for o in [*train, *validation]),
        )
        return net

    @torch.no_grad()
    def response(self, p):
        return self(torch.tensor(p[None], dtype=torch.float32))[0].numpy()

    def detect(self, middle):
        p = profile(middle)
        if p is None:
            return None
        active = self.response(p) > self.limit
        margin = round(self.width)
        active[:margin] = active[-margin:] = False
        if not active.any():
            return None
        x = np.flatnonzero(active)
        y = np.arange(middle.shape[0])[:, None]
        # Extend across both sides of a step where the material is interrupted.
        mask = np.zeros(middle.shape, bool)
        for i in x:
            local = slice(i - margin // 2, i + margin // 2 + 1)
            row = p[1, local]
            mask[:, local] |= (y >= row.min() - self.width * 0.6) & (
                y <= row.max() + self.width * 0.6
            )
        return mask
