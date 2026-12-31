"""Learn conserved and synchronized appearance from unordered normal item sets."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def radius(points):
    """Set one shared image scale from typical nearest-neighbor separation."""
    if (
        points.ndim != 3
        or points.shape[1] < 2
        or points.shape[2] != 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected finite sets of at least two points")
    distance = np.linalg.norm(points[:, :, None] - points[:, None], axis=-1)
    diag = np.arange(points.shape[1])
    distance[:, diag, diag] = np.inf
    return max(1, round(float(np.median(distance.min(-1))) / 2))


def appearance(image, points, r):
    # No absolute coordinates or landmark ranks enter the encoder.
    patches = np.stack(
        [
            cv.resize(
                cv.getRectSubPix(image, (2 * r + 1, 2 * r + 1), tuple(map(float, p))),
                (32, 32),
                interpolation=cv.INTER_AREA,
            )
            for p in points
        ]
    )
    y, x = np.ogrid[-16:16, -16:16]
    gray = np.stack([cv.cvtColor(p, cv.COLOR_BGR2GRAY) for p in patches]).astype("f")
    detail = np.stack([abs(v - cv.blur(v, (5, 5))) for v in gray])
    features = np.concatenate([patches.astype("f"), detail[..., None]], axis=-1)
    out = []
    for size in (4, 8, 16):
        data = features[:, x * x + y * y < size * size]
        out.extend([data.mean(1), data.std(1), data.min(1), data.max(1)])
    return np.concatenate(out, 1)


def dependence(values):
    """Average centered product for two different items in the same set."""
    x = values - values.mean((0, 1))
    n = x.shape[1]
    if n < 2:
        raise ValueError("Need at least two items")
    power = x.square().sum(1).mean(0)
    return (x.sum(1).square().mean(0) - power) / ((n - 1) * power.clamp_min(1e-6))


@dataclass
class Encoder:
    mean: torch.Tensor
    scale: torch.Tensor
    network: nn.Module

    @torch.no_grad()
    def __call__(self, data):
        x = (torch.as_tensor(data, dtype=torch.float32) - self.mean) / self.scale
        return self.network(x).sigmoid().numpy()


def fit(data, seed, steps=250):
    if data.ndim != 3 or data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Need finite photo by item by feature data")
    x = torch.tensor(data, dtype=torch.float32)
    mean = x.mean((0, 1))
    scale = x.std((0, 1), unbiased=False).clamp_min(0.001)
    x = (x - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[-1], 48), nn.SiLU(), nn.Linear(48, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            z = net(x + torch.randn_like(x) * 0.04).sigmoid()
            conserved, same = dependence(z)
            loss = (
                (x.shape[1] - 1) * conserved
                - same
                - z.var((0, 1), unbiased=False).sum()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return Encoder(mean, scale, net.eval())


def assess(values):
    if values.ndim != 3 or values.shape[2] != 2:
        raise ValueError("Expected two scores per item")
    n = values.shape[1]
    scores = dependence(torch.tensor(values)).tolist()
    counts = (values > 0.5).sum(1)
    hist = np.bincount(counts[:, 0], minlength=n + 1)
    return {
        "conservation": -(n - 1) * scores[0],
        "synchrony": scores[1],
        "frequencies": hist.tolist(),
        "same_sets": int(np.isin(counts[:, 1], [0, n]).sum()),
        "positive_rates": (values > 0.5).mean((0, 1)).tolist(),
    }


def shuffled(x, seed):
    return (
        np.random.default_rng(seed)
        .permutation(x.reshape(-1, x.shape[-1]))
        .reshape(x.shape)
    )
