"""Learn to localize overlapping ends and detached fragments between landmarks."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .continuity import profile


def fit_profile(profiles, width, seed, steps=400, *, pure_steps=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(2, 24, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(24, 24, 5, dilation=2, padding=4),
        nn.SiLU(),
        nn.Conv1d(24, 24, 5, dilation=3, padding=6),
        nn.SiLU(),
        nn.Conv1d(24, 1, 1),
    )

    # Measure thickness and center changes independently of absolute position.
    def features(x):
        h, c = x.unbind(1)
        return torch.stack(
            [
                h / width - 1,
                torch.diff(c, prepend=c[:, :1]).clamp(-width, width) / width,
            ],
            1,
        )

    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 96
    for step in range(steps):
        batch = []
        target = np.zeros((48, n), "f")
        for i, j in enumerate(rng.integers(len(profiles), size=len(target))):
            p = profiles[j]
            start = rng.integers(p.shape[1] - n + 1)
            v = p[:, start : start + n].copy()
            if i % 3:
                mid = rng.integers(n // 3, 2 * n // 3)
                length = rng.integers(1, n // 2) if i % 3 == 1 else rng.integers(1, 6)
                shift = rng.choice([-1, 1]) * rng.uniform(0.35, 1.5) * width
                a = mid - length // 2
                # Control experiment replaces half the narrow edits with a pure step.
                b = a if pure_steps and i % 6 == 2 else a + length
                v[1, b:] += shift
                v[1, a:b] += shift * 0.5
                v[0, a:b] += (
                    min(width, abs(shift))
                    if i % 3 == 1
                    else -rng.uniform(0.1, 0.7) * width
                )
                v[0, a:b] = v[0, a:b].clip(0)
                target[i, max(0, a - 1) : b + 1] = 1
            batch.append(v)
        y = net(features(torch.tensor(np.stack(batch), dtype=torch.float32)))[:, 0]
        loss = F.binary_cross_entropy_with_logits(y, torch.from_numpy(target))
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def field(p):
        return net(features(torch.tensor(p[None], dtype=torch.float32)))[0, 0].numpy()

    return field


def tile(mask, x, rng):
    h, _ = mask.shape
    p = mask[:, x : x + 112]
    y = np.nonzero(p)[0]
    start = np.clip(
        (int(np.median(y)) if y.size else h // 2) + rng.integers(-9, 10) - 36, 0, h - 72
    )
    return p[start : start + 72].astype("f")


def edit(im, rng, mode, width):
    """Simulate touching ends, overlaps and loose fragments with separate targets.

    Intact and attenuated strips are negatives. Label the envelope for a join
    and only the inserted pixels for a detached fragment.
    """
    a = np.zeros_like(im)
    off = rng.choice((-1, 1)) * rng.uniform(0.35, 1.8)
    if mode == 0:
        return im, a
    length = rng.integers(1, 56)
    x = (im.shape[1] - length) // 2 + rng.integers(-13, 14)
    y = x + length

    def move(p, s):
        return cv.warpAffine(p, np.float32([[1, 0, 0], [0, 1, s]]), p.shape[::-1])

    if mode in (1, 2, 3, 4):
        if mode == 1:
            y = x + rng.integers(0, 5)
        z = move(im, off * width)
        out = im.copy()
        out[:, y:] = z[:, y:]
        out[:, x:y] = np.maximum(im[:, x:y], z[:, x:y])
        if mode == 1:
            out[:, x:y] = rng.uniform(0.2, 0.8) * out[:, x:y]
        full = np.maximum(im, z)
        left = x - 2
        right = y + 2
        a[:, left:right] = (
            np.maximum.accumulate(full[:, left:right], 0)
            * np.maximum.accumulate(full[::-1, left:right], 0)[::-1]
        )
        return out, a
    if mode in (5, 6):
        z = move(im, np.sign(off) * rng.uniform(1.5, 3.8) * width)
        a[:, x:y] = z[:, x:y]
        return np.maximum(im, a), a
    out = im.copy()
    out[:, x : x + rng.integers(1, 6)] *= rng.uniform(0, 0.8)
    return out, a


class Span(nn.Module):
    def __init__(self):
        super().__init__()

        def layer(i, o, d=1, s=1):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, stride=s, padding=d, dilation=d), nn.SiLU()
            )

        self.stem = nn.Sequential(layer(1, 12, s=2), layer(12, 12))
        self.deep = nn.Sequential(
            layer(12, 16, s=2),
            layer(16, 16),
            layer(16, 16, 2),
            layer(16, 16, 3),
            layer(16, 16, 4),
        )
        self.end = nn.Sequential(layer(28, 16), layer(16, 12), nn.Conv2d(12, 1, 1))

    def forward(self, x):
        a = self.stem(x[:, None])
        b = F.interpolate(
            self.deep(a), size=a.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.end(torch.cat([a, b], 1))[:, 0]


def fit_field(masks, width, seed, steps=650):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Span().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    tiles = [
        tile(m, rng.integers(m.shape[1] - 111), rng) for m in masks for _ in range(4)
    ]
    for step in range(steps):
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.001
        data = [
            edit(tiles[j], rng, i % 8, width)
            for i, j in enumerate(rng.integers(len(tiles), size=24))
        ]
        x, y = map(np.stack, zip(*data))
        out = net(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            out,
            F.avg_pool2d(torch.from_numpy(y[:, None]), 2)[:, 0],
            pos_weight=torch.tensor(3.0),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def field(net, m):
    z = net(torch.tensor(m[None], dtype=torch.float32))[0].numpy()
    return cv.resize(z, m.shape[::-1])


def field_peak(m):
    z = cv.blur(m, (5, 5))
    return z.max()


@dataclass
class JoinDetector:
    response: Callable[[np.ndarray], np.ndarray]
    net: Span
    margin: int
    profile_limit: float = 0.0
    field_limit: float = 0.0

    def peak(self, p):
        return float(self.response(p)[self.margin : -self.margin].max())

    @classmethod
    def learn(cls, train, validation, width, seed, *, pure_steps=False):
        margin = max(1, round(width))

        def valid(m):
            return (
                m.shape[0] >= 72 and m.shape[1] >= max(112, 2 * margin + 1) and m.any()
            )

        if (
            width <= 0
            or not train
            or not validation
            or not all(map(valid, train + validation))
        ):
            return None
        profiles = [profile(m) for m in train]
        with torch.random.fork_rng(devices=[]):
            detector = cls(
                fit_profile(profiles, width, seed, pure_steps=pure_steps),
                fit_field(train, width, seed),
                margin,
            )
        # Both views must exceed their strongest response on intact examples.
        for mask in train + validation:
            detector.profile_limit = max(
                detector.profile_limit, detector.peak(profile(mask))
            )
            detector.field_limit = max(
                detector.field_limit, float(field_peak(field(detector.net, mask)))
            )
        return detector

    def detect(self, middle):
        mask = middle > 0
        if mask.shape[1] <= 2 * self.margin or not mask.any():
            return None
        if self.peak(profile(mask)) <= self.profile_limit:
            return None
        logits = field(self.net, mask)
        if field_peak(logits) > self.field_limit:
            return logits > 0
        return None
