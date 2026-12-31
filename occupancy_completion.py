"""Reconstruct local appearance quantities from the rest of a normal scene."""

import numpy as np
import torch
from torch import nn

from moving_groups import Appearance


def zones(shape, side):
    h, w = shape
    if not 1 <= side <= min(h, w):
        raise ValueError("Every zone needs at least one cell")
    y, x = np.indices(shape)
    return (y * side // h) * side + (x * side // w)


def inventory(weights, labels):
    # Disjoint supports prevent hidden cells from leaking through adjacent bins.
    count = np.bincount(labels.ravel())
    index = labels.ravel().argsort()
    flat = weights.reshape(len(weights), labels.size, -1)
    return (
        np.add.reduceat(flat[:, index], np.r_[0, count.cumsum()[:-1]], axis=1)
        / count.astype("f")[None, :, None]
    )


def partition(side, width, dy=0, dx=0):
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    return (((y + dy) // width) % 2 * 2 + ((x + dx) // width) % 2).flatten()


class Completion(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.register_buffer("mean", data.mean(0))
        self.register_buffer("scale", data.std(0, unbiased=False).clamp_min(0.02))
        sites, k = self.mean.shape
        self.side = int(np.sqrt(sites))
        if self.side**2 != sites or self.side < 4:
            raise ValueError(
                "Completion requires a square grid at least four zones wide"
            )
        self.net = nn.Sequential(
            nn.Linear(sites * (k + 1), 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, sites * k),
        )

    def forward(self, data, hidden):
        x = (data - self.mean) / self.scale
        flag = hidden[None, :, None].expand(len(data), -1, -1)
        features = torch.cat([x.masked_fill(flag, 0), flag.float()], -1)
        return self.net(features.flatten(1)).reshape_as(x)

    @classmethod
    def fit(cls, train, seed, steps=600):
        data = torch.as_tensor(train, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(data)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            for _ in range(steps):
                width = int(torch.randint(1, 4, ()))
                dy, dx, part = torch.randint(4, (3,)).tolist()
                hidden = partition(net.side, width, dy, dx) == part
                batch = data[torch.randint(len(data), (64,))]
                target = (batch - net.mean) / net.scale
                loss = (net(batch, hidden) - target)[:, hidden].square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, data, width):
        x = torch.tensor(data, dtype=torch.float32)
        pred = torch.zeros_like(x)
        for part in range(4):
            hidden = partition(self.side, width) == part
            pred[:, hidden] = self(x, hidden)[:, hidden]
        restored = (self.mean + self.scale * pred).clamp_min(0)
        total = restored.sum(-1, keepdim=True)
        return torch.where(
            total > 0, restored / total.clamp_min(1e-8), self.mean
        ).numpy()


def discrepancy(observed, expected):
    # Sum of positive missing fractions equals total excess for probability vectors.
    return np.maximum(expected - observed, 0).sum(-1)


def calibrate(errors):
    center = np.median(errors, axis=0)
    mad = np.median(abs(errors - center), axis=0)
    scale = mad.clip(max(0.005, float(np.median(mad))))
    return center + scale * ((errors - center) / scale).max()


class Occupancy:
    def __init__(self, train, valid, seed, side=8, encoder=Appearance):
        self.encoder = encoder.fit(train, seed)
        self.labels = zones(train.shape[1:3], side)
        a = self.transform(train)
        self.model = Completion.fit(a, seed)
        data = self.transform(valid)
        self.diagnostics = {}
        mean_errors = discrepancy(data, self.model.mean.numpy())
        self.cutoffs = {"mean": calibrate(mean_errors)}
        for name, pred in self.expected(data).items():
            err = discrepancy(data, pred)
            if name != "mean":
                self.cutoffs[name] = calibrate(err)
            self.diagnostics[name] = [
                float(err.mean()),
                float(discrepancy(data, np.roll(pred, 1, axis=0)).mean()),
            ]

    def transform(self, data):
        return inventory(self.encoder.assign(data), self.labels)

    def expected(self, data):
        return {
            "mean": np.broadcast_to(self.model.mean.numpy(), data.shape),
            "single": self.model.predict(data, 1),
            "block": self.model.predict(data, 2),
        }

    def predict(self, data):
        observed = self.transform(data)
        return {
            key: (discrepancy(observed, pred) > self.cutoffs[key])[:, self.labels]
            for key, pred in self.expected(observed).items()
        }
