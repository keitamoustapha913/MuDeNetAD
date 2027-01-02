"""Learn which gaps need an outline extended over displaced material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_part_loss as loss
from .shared_patch_completion import grow


def bend(c, ref, rng):
    """Move material on one side of a random cut toward the crop center."""
    h = len(c)
    center = (h - 1) * 0.5
    y, x = rng.choice(np.argwhere(ref > ref.max() * 0.75))
    angle = np.arctan2(y - center, x - center)
    dx, dy = np.cos(angle), np.sin(angle)
    yy, xx = np.mgrid[:h, :h].astype("f")
    a, b = xx - x, yy - y
    sign = rng.choice([-1, 1])
    across = (b * dx - a * dy) * sign
    r = rng.uniform(17, 35)
    strength = rng.uniform(5, 15)
    fade = np.clip(1 - np.hypot(a, b) / r, 0, 1)
    area = (across > 0) & (fade > 0) & (ref > ref.max() * 0.08)
    fg = (c.mean(-1) > np.percentile(c, 30) + 25) & area
    v = fade * strength
    u = np.float32(xx + dx * v)
    w = np.float32(yy + dy * v)

    def warp(img):
        return cv.remap(img, u, w, cv.INTER_LINEAR)

    moved = warp(fg.astype("f"))
    fill = np.minimum(c[:6, :6].mean((0, 1)), 90) * rng.uniform(0.5, 1.1)
    base = np.where(fg[..., None], fill, c)
    alpha = cv.GaussianBlur(moved, (3, 3), 0.55)[..., None]
    transfer = warp(c).astype("f") * rng.uniform(0.85, 1.25)
    image = np.clip(base * (1 - alpha) + alpha * transfer, 0, 255).astype("B")
    mask = (fg | (moved > 0.3)) & (fade > 0.08)
    return image, mask


def examples(check, bank, seed, repeats=1):
    """Use the same warning generator for real and simulated images."""
    rng = np.random.default_rng(seed)
    for is_bend, edit in [(True, bend), (False, loss.synth)]:
        for i in range(0, len(bank) * repeats, 16):
            pairs = [
                edit(bank[j % len(bank)], check.model[1].numpy(), rng)
                for j in range(i, min(i + 16, len(bank) * repeats))
            ]
            fields = loss.response(check.model, [c for c, _ in pairs])
            for (c, target), z in zip(pairs, fields, strict=True):
                if target.any():
                    yield is_bend, c, target, z


def ray(c):
    """Unwrap 128 directions around the center of the detected part."""
    h = len(c)
    theta = np.arange(128) * np.pi / 64
    r = np.arange(32)[:, None] * (h / 78)
    xx = (h - 1) / 2 + np.cos(theta) * r
    yy = (h - 1) / 2 + np.sin(theta) * r
    return cv.remap(c.astype("f"), xx.astype("f"), yy.astype("f"), cv.INTER_LINEAR).T


def aligned(c, initial):
    y, x = np.array(np.where(initial)).mean(1) - (len(c) - 1) / 2
    start = round(np.arctan2(y, x) * 64 / np.pi)
    return np.roll(ray(c.mean(-1)), 64 - start, 0)[:, :26] / 100 - 1


def features(c, initial):
    g = ray(c.mean(-1))
    return np.hstack([g / 100 - 1, (g - np.median(g, axis=0)) / 60, ray(initial)])


@torch.random.fork_rng(devices=[])
def train_gate(seed, rows):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack([aligned(c, m) for _, c, _, m in rows])).transpose(1, 2)
    y = torch.tensor([v[0] for v in rows]).float()
    net = nn.Sequential(
        nn.Conv1d(x.shape[1], 16, 5, 2, 2),
        nn.SiLU(),
        nn.Conv1d(16, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(384, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(300):
        ids = torch.randint(len(x), (32,))
        inp = x[ids]
        if j % 2:
            inp = inp.flip(-1)
        z = net(inp).flatten()
        l = nn.functional.binary_cross_entropy_with_logits(z, y[ids])
        opt.zero_grad()
        l.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, signals):
    x = torch.tensor(np.stack(signals)).transpose(1, 2)
    return ((net(x) + net(x.flip(-1))) / 2).numpy().ravel()


@torch.random.fork_rng(devices=[])
def train_extent(seed, rows):
    torch.manual_seed(seed)
    x = torch.tensor(
        np.stack([features(c, initial) for _, c, _, initial in rows])
    ).transpose(1, 2)
    y = torch.tensor(np.stack([ray(m) for _, _, m, _ in rows])).transpose(1, 2)
    layers = []
    ch = x.shape[1]
    for d in (1, 2, 4, 8, 4, 2):
        layers.extend(
            [
                nn.Conv1d(ch, 32, 3, padding=d, dilation=d, padding_mode="circular"),
                nn.SiLU(),
            ]
        )
        ch = 32
    net = nn.Sequential(*layers, nn.Conv1d(ch, 32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(600):
        ids = torch.randint(len(x), (16,))
        a = x[ids]
        b = y[ids]
        if j % 2:
            a = a.flip(-1)
            b = b.flip(-1)
        z = net(a)
        l = nn.functional.binary_cross_entropy_with_logits(
            z, b, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        l.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def field(net, c, initial):
    x = torch.tensor(features(c, initial)).T
    b = net(torch.stack([x, x.flip(-1)])).transpose(1, 2)
    f = (b[0] + b[1].flip(0)).numpy() / 2
    h = len(c)
    v, u = np.mgrid[:h, :h] - (h - 1) * 0.5
    radius = np.hypot(u, v) * (78 / h)
    angle = np.arctan2(v, u) * 64 / np.pi
    result = cv.remap(
        f,
        radius.astype("f"),
        angle.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )
    return np.where(radius < 31, result, -30)


def dice(mask, target):
    return 200 * (mask & target).sum() / (mask.sum() + target.sum())


def calibrate(extent, samples):
    """Select a cutoff on simulated bends that overlap an initial warning."""
    values = []
    levels = range(-3, 4)
    for bent, c, target, z in samples:
        if bent:
            initial = loss.outline(z, len(c))
            if (initial & target).any():
                scores = field(extent, c, initial)
                values.append([dice(grow(scores, initial, u), target) for u in levels])
    if not values:
        return None
    return levels[np.argmax(np.mean(values, axis=0))]


@dataclass
class Check:
    base: loss.Check
    gate: nn.Module | None
    extent: nn.Module | None
    level: int | None
    methods = ("prior", "original", "fixed", "always", "joint")

    @classmethod
    def learn(cls, images, valid, seed):
        base = loss.Check.learn(images, valid, seed)
        if base is None:
            return None

        def bank(group):
            return [c for im in group for _, _, c in loss.crops(im, base.moving)]

        rows = []
        for bent, c, target, z in examples(base, bank(images), seed + 726, 2):
            initial = loss.outline(z, len(c))
            if (initial & target).any():
                rows.append((bent, c, target, initial))
        if len({r[0] for r in rows}) < 2:
            return cls(base, None, None, None)
        gate = train_gate(seed, rows)
        extent = train_extent(seed, rows)
        level = calibrate(extent, examples(base, bank(valid), 683))
        return cls(base, gate, extent, level)

    def complete(self, c, z):
        initial = loss.outline(z, len(c))
        out = dict.fromkeys(self.methods[1:], initial)
        if not initial.any() or self.level is None:
            return out
        scores = field(self.extent, c, initial)
        out["fixed"] = grow(scores, initial, 0)
        out["always"] = grow(scores, initial, self.level)
        if predict(self.gate, [aligned(c, initial)])[0] > 0:
            out["joint"] = out["always"]
        return out

    def options(self, image, prior):
        out = dict.fromkeys(self.methods, prior)
        if prior.any():
            return out
        group = loss.crops(image, self.base.moving)
        if not group:
            return out
        tiles = [c for _, _, c in group]
        fields = loss.response(self.base.model, tiles)
        proposals = [loss.proposal(c, z) for c, z in zip(tiles, fields, strict=True)]
        values = self.base.scores(proposals)["joint"]
        for i in np.flatnonzero(values > self.base.limits["joint"]):
            x, y, c = group[i]
            for key, mask in self.complete(c, fields[i]).items():
                if out[key] is prior:
                    out[key] = prior.copy()
                out[key][y : y + len(c), x : x + len(c)] |= mask
        return out


@dataclass
class Inspector:
    base: loss.Previous
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            loss.Previous.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
