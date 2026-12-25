"""Predict a hidden block from nonadjacent normal image measurements."""

import numpy as np
import torch
from torch import nn

from .grid_context import SIZE


def partitions():
    y, x = np.indices((SIZE, SIZE))
    for top in range(0, SIZE, 4):
        for left in range(0, SIZE, 4):
            distance = np.maximum.reduce([top - y, y - top - 3, left - x, x - left - 3])
            yield distance <= 0, distance > 1


def predict_blocks(train, query, *, shuffle=None):
    """Fit regularized linear predictors in image space, excluding a one-cell rim."""
    pred = np.empty_like(query)
    rng = np.random.default_rng(shuffle)
    for hidden, visible in partitions():
        context = train[:, visible].reshape(len(train), -1)
        target = train[:, hidden].reshape(len(train), -1)
        if shuffle is not None:
            target = rng.permutation(target)
        gram = context @ context.T / context.shape[1]
        weights = np.linalg.solve(gram + 0.25 * np.eye(len(train)), target)
        proj = query[:, visible].reshape(len(query), -1) @ context.T / context.shape[1]
        pred[:, hidden] = (proj @ weights).reshape(len(query), -1, query.shape[-1])
    return pred


def evidence(train, query, *, shuffle=None):
    """Return observed values and independent predictions from two normal subsets."""
    center = train.mean(0)
    scale = train.std(0).clip(3)
    z = (train - center) / scale
    x = (query - center) / scale
    a, b = np.array_split(z, 2)
    first = predict_blocks(a, x, shuffle=shuffle)
    second = predict_blocks(b, x, shuffle=None if shuffle is None else shuffle + 1)
    return torch.from_numpy(
        np.stack([x, (first + second) / 2, abs(first - second) / 2], axis=-1)
    ).float()


class Reliability(nn.Module):
    """Estimate how much to trust a prediction from its size and disagreement."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, data):
        pred, spread = data[..., 1:].unbind(-1)
        gain, noise = self.net(torch.stack([pred.abs(), spread], -1)).unbind(-1)
        return pred * gain.sigmoid() * 2, 0.1 + nn.functional.softplus(noise)

    @classmethod
    def fit(cls, batches, seed, steps=600):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls()
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for i in range(steps):
                rows = batches[i % len(batches)].reshape(-1, 3)
                sample = rows[torch.randint(len(rows), (2048,))]
                mean, scale = net(sample)
                loss = (
                    scale.log() + 0.5 * ((sample[:, 0] - mean) / scale).square()
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def residual(self, data):
        mean, scale = self(data)
        return (data[..., 0] - mean) / scale


def calibrate(val, test):
    """Normalize each channel using held-out normals, excluding each from itself."""
    if len(val) < 2:
        raise ValueError("Need at least two validation images")
    squared = val.double().square()
    other = (squared.sum(0) - squared) / (len(val) - 1)
    peaks = (squared / other.clamp_min(0.04)).mean(-1).flatten(1).amax(1)
    fields = (test.double().square() / squared.mean(0).clamp_min(0.04)).mean(-1)
    return peaks.tolist(), fields.float().numpy()


def association(history):
    """Measure which cells could be predicted on held-out normal photographs."""
    x, y = history[..., :2].unbind(-1)
    return (x * y).mean(0) / (x.square().mean(0) * y.square().mean(0)).clamp_min(
        0.0001
    ).sqrt()


class Compatibility(nn.Module):
    """Recognize exchanges between normal images at the same location."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )

    def forward(self, x, y, spread, corr):
        features = torch.stack(
            [x.abs(), y.abs(), (x - y).abs(), x * y, spread, corr.expand_as(x)], -1
        )
        return self.net(features).squeeze(-1)

    @classmethod
    def fit(cls, batches, seed, steps=600):
        sets = []
        for data in batches:
            for a, b in (data.chunk(2), data.chunk(2)[::-1]):
                sets.append((association(a).flatten(), b.reshape(len(b), -1, 3)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for i in range(steps):
                corr, rows = sets[i % len(sets)]
                idx = torch.randint(len(rows), (1024,))
                column = torch.randint(len(corr), (1024,))
                x, y, d = rows[idx, column].unbind(-1)
                other = rows[
                    (idx + torch.randint(1, len(rows), idx.shape)) % len(rows),
                    column,
                    0,
                ]
                paired = model(x, y, d, corr[column])
                exchanged = model(other, y, d, corr[column])
                loss = (
                    nn.functional.softplus(paired) + nn.functional.softplus(-exchanged)
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def score(self, data, corr):
        # A softplus converts log odds of an exchange to nonnegative surprise.
        chunks = []
        for part in data.split(16):
            logits = self(*part.unbind(-1), corr)
            chunks.append(nn.functional.softplus(logits))
        return torch.cat(chunks)
