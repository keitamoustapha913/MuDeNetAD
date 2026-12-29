"""Learn whether an unexplained object has a visible opening."""

from dataclasses import dataclass

import numpy as np
import torch

from .site_arc_gap import collect, polar


def encode(x):
    return ((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 12))[:, None]


def fit(data, lo, seed, steps=350):
    from torch import nn

    x = torch.tensor(np.median(data, axis=2).reshape(-1, data.shape[-1]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, dilation=2, padding=4),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, dilation=4, padding=8),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            p = x[torch.randint(len(x), (64,))]
            scale = 0.45 + 1.35 * torch.rand(64, 1)
            t = torch.arange(x.shape[1])[None] / scale
            t = t.clamp(0, x.shape[1] - 1)
            a = (
                p.gather(1, t.long()) * (1 - t.frac())
                + p.gather(1, t.ceil().long()) * t.frac()
            )
            target = (t < lo).float()
            # fill the center for the second half
            a[32:] = torch.where(t[32:] < lo, p[32:].amax(1, keepdim=True), a[32:])
            target[32:] = 0
            a = a + torch.randn_like(a) * 4
            logits = net(encode(a))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def confidence(net, profiles):
    logits = net(encode(torch.tensor(profiles, dtype=torch.float32)))[:, 0]
    return logits.cumsum(1).max(1).values.numpy()


def calibration(profiles):
    rng = np.random.default_rng(93)
    p = np.arange(profiles.shape[1])
    scales = rng.uniform(0.45, 1.35, len(profiles))
    return np.stack(
        [np.interp(p / s, p, x) for x, s in zip(profiles, scales, strict=True)]
    ).astype("f")


def inner_disk(shape, center, row):
    """Recenter with the first angular harmonic of the observed edge distances."""
    med = np.median(row, 0)
    r = np.diff(med).argmax() + 0.5
    a = np.arange(row.shape[1] - 1) + 0.5
    hits = (
        np.where(abs(a - r) <= r * 0.4, np.diff(row, axis=1), -np.inf).argmax(1) + 0.5
    )
    theta = np.arange(len(row)) * 2 * np.pi / len(row)
    offsets = np.stack([np.cos(theta), np.sin(theta)], 1)
    new = center + 2 * np.mean((hits - r)[:, None] * offsets, axis=0)
    lengths = np.linalg.norm(center + hits[:, None] * offsets - new, axis=1)
    radius = np.quantile(lengths, 0.1)
    y, x = np.ogrid[: shape[0], : shape[1]]
    return np.hypot(y - new[1], x - new[0]) < radius


@dataclass
class Aperture:
    net: torch.nn.Module
    side: int
    limit: float

    @classmethod
    def learn(cls, compact, train, validation, seed):
        if not len(train) or not len(validation) or len(compact.pattern) < 16:
            return None
        _, data = collect(train, compact)
        profile = np.median(data, axis=(0, 1, 2))
        active = np.flatnonzero(profile > (profile.max() + profile.min()) / 2)
        if len(active) < 2 or active[0] == 0 or active[-1] == len(profile) - 1:
            return None
        net = fit(data, int(active[0]), seed)
        _, held = collect(validation, compact)
        profiles = np.median(held, axis=2).reshape(-1, len(profile))
        limit = np.quantile(confidence(net, calibration(profiles)), 0.01)
        if limit <= 0:
            return None
        return cls(net, len(compact.pattern), float(limit))

    def predict(self, image, prior):
        if not prior.any():
            return prior
        center = np.argwhere(prior).mean(0)[::-1]
        row = polar(image, center[None], self.side)[0]
        if confidence(self.net, np.median(row, axis=0, keepdims=True))[0] < self.limit:
            return prior
        disk = inner_disk(prior.shape, center, row)
        if (disk & ~prior).any() or disk.sum() >= prior.sum() / 2:
            return prior
        return prior & ~disk
