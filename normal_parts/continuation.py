"""Estimate a missing continuation from prefixes of intact normal parts."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .paired_extent import adjust, aligned, lengths


def collect(images, pair):
    inv = pair.inventory
    ext = pair.extent
    data = []
    for image in images:
        points, scores = inv.model.locate(image)
        if scores[1] >= inv.threshold:
            data.append(aligned(image, points[:2], inv.radius)[0])
    if not data:
        return None
    data = np.stack(data)
    ends = lengths(ext.net, data)
    keep = np.max(abs(np.sort(ends, axis=1) - ext.expected), axis=1) <= ext.tolerance
    if not keep.any():
        return None
    views = data[keep].reshape(-1, 49, 106)
    y, x = np.indices((49, 106))
    grid = np.broadcast_to(np.stack([x, y], -1).astype(float), (*views.shape, 2))
    offsets = adjust(views, grid, ends[keep].ravel())[:, 24, :, 1] - 24
    return views, offsets


def prefix(x, stop):
    return x.masked_fill(torch.arange(x.shape[-1]) >= stop[:, None, None, None] - 3, 0)


def train(views, offsets, expected, seed, steps=500):
    short, long = map(int, expected)
    data = torch.tensor(views[:, None, :, :short], dtype=torch.float) / 128 - 1
    target = torch.tensor(offsets[:, [5, long]], dtype=torch.float)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 7 * ((short + 7) // 8), 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for i in range(steps):
            ids = torch.randint(len(data), (48,))
            stop = torch.randint(int(short * 0.35), short, (len(ids),))
            x, y = data[ids], target[ids]
            if i % 2:
                x, y = x.flip(2), -y
            # Vary the landmark and direction together with their target line.
            delta = torch.randn(len(ids), 2) * torch.tensor([3.0, 9.0])
            shift = delta[:, :1] + (delta[:, 1:] - delta[:, :1]) * (
                torch.arange(short) - 5
            ) / (long - 5)
            grid = torch.empty(len(ids), 49, short, 2)
            grid[..., 0] = torch.linspace(-1, 1, short)
            grid[..., 1] = torch.linspace(-1, 1, 49)[:, None] - shift[:, None] / 24
            x = F.grid_sample(x, grid, padding_mode="border", align_corners=True)
            y = y + delta
            score = net(prefix(x, stop))
            loss = F.smooth_l1_loss(score, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, views, observed, expected):
    short, long = map(int, expected)
    x = torch.tensor(views[:, None, :, :short], dtype=torch.float) / 128 - 1
    x = prefix(x, torch.as_tensor(observed))
    a, b = ((net(x) - net(x.flip(2))) * 0.5).numpy().T
    return a[:, None] + (b - a)[:, None] * (np.arange(106) - 5) / (long - 5)


def control(views, offsets, net, expected):
    """Compare extrapolations with the full fit on intact held-out parts."""
    short, long = map(int, expected)
    y, x = np.indices((49, 106))
    grid = np.broadcast_to(np.stack([x, y], -1).astype(float), (*views.shape, 2))
    results = {}
    for stop in range(round(0.35 * short), short, 5):
        observed = np.full(len(views), stop)
        partial = views.copy()
        partial[:, :, stop - 3 :] = 0
        old = adjust(partial, grid, observed)[:, 24, :, 1] - 24
        new = predict(net, views, observed, expected)
        results[str(stop)] = {
            key: float(np.mean(abs(est[:, stop:long] - offsets[:, stop:long])))
            for key, est in [
                ("initial", np.zeros_like(old)),
                ("adjusted", old),
                ("learned", new),
            ]
        }
    return results


def learn(pair, images, validation, seed):
    training = collect(images, pair)
    held = collect(validation, pair)
    if training is None or held is None:
        return None, {}
    expected = pair.extent.expected
    net = train(*training, expected, seed)
    scores = control(*held, net, expected)
    error = {
        key: np.mean([r[key] for r in scores.values()])
        for key in ("initial", "adjusted", "learned")
    }
    enabled = bool(error["learned"] < min(error["initial"], error["adjusted"]))
    return net if enabled else None, {
        "training": len(training[0]),
        "validation": len(held[0]),
        "enabled": enabled,
        "errors": scores,
    }
