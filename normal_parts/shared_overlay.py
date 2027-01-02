"""Recognize translucent overlays on automatically discovered items."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_patch_completion as previous
from .shared_cut_texture import content
from .shared_fissure import collect, groups, scores, surface


def veil(c, rng):
    y, x = rng.integers(8, 72, 2)
    theta = rng.uniform(0, np.pi)
    dy, dx = np.ogrid[-y : 80 - y, -x : 80 - x]
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = dy * np.cos(theta) - dx * np.sin(theta)
    a, b = rng.uniform(12, 43), rng.uniform(5, 16)
    d = np.maximum(abs(u) - a, abs(v) - b)
    m = d < 0
    alpha = cv.GaussianBlur(m.astype("f"), (0, 0), rng.uniform(0.35, 0.8))[..., None]
    mix = rng.uniform(0.06, 0.32)
    base = cv.GaussianBlur(c.astype("f"), (0, 0), rng.uniform(0.2, 1.3))
    surface = base * (1 - mix) + rng.uniform(150, 255) * mix + rng.normal(0, 3, 3)
    surface += np.exp(-(d**2) / 1.3)[..., None] * rng.uniform(-20, 25)
    return np.clip(c * (1 - alpha) + surface * alpha, 0, 255).astype("B"), m


@torch.random.fork_rng(devices=[])
def train(healthy, edited, seed, *, grid=10):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.AvgPool2d(4) if grid == 10 else nn.AdaptiveAvgPool2d(grid),
        nn.Flatten(),
        nn.Linear(grid * grid, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    x = torch.from_numpy(np.concatenate([healthy, edited]))[:, None] / 5
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(400):
        ids = torch.cat(
            (
                torch.randint(len(healthy), (32,)),
                torch.randint(len(healthy), len(x), (32,)),
            )
        )
        z = net(x[ids].rot90(i % 4, (-1, -2))).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, (ids >= len(healthy)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, arr):
    x = torch.from_numpy(np.stack(arr))[:, None] / 5
    return (
        torch.stack([net(x.rot90(i, (-1, -2))) for i in range(4)])
        .mean(0)
        .numpy()
        .ravel()
    )


def outline(z, level, w):
    """Trace the positive region at the strongest local response."""
    smoothed = cv.blur(z, (3, 3))
    _, labels = cv.connectedComponents((smoothed > level).astype("B"))
    center = np.unravel_index(cv.blur(z, (5, 5)).argmax(), z.shape)
    region = (labels == labels[center]) & (labels > 0)
    return cv.resize(region.astype("f"), (w, w)) > 0.5


def level_score(fields, targets, level):
    dice = []
    for z, truth in zip(fields, targets, strict=True):
        m = outline(z, level, 80)
        dice.append(2 * (m & truth).sum() / (m.sum() + truth.sum()))
    return np.mean(dice)


def review(nets, fields):
    positive = np.maximum(fields, 0)
    return np.mean([score(net, positive) for net in nets], axis=0)


def peak(z):
    return cv.blur(z, (5, 5)).max()


def simulated(net, crops, seed):
    rng = np.random.default_rng(seed)
    images, targets = zip(*(veil(c, rng) for c in crops), strict=True)
    return scores(net, images), targets


@dataclass
class Check:
    parts: list
    net: nn.Module
    reviewers: list
    peak_limit: float
    limit: float
    level: int
    methods = ("prior", "peak", "fixed", "joint")

    @classmethod
    def learn(cls, images, valid, seed):
        regions = surface.select(images, surface.Blends.learn(images, valid, seed))
        parts = surface.Portions.learn(regions, images, valid, seed)
        if not parts:
            return None
        crops = content(collect(images, parts))
        validation = [
            c for im in valid for _, row in groups(im, parts) for _, _, _, c in row
        ]
        if not crops or not validation:
            return None
        net = surface.train(
            crops, crops, seed, steps=650, edit=lambda c, _, rng: veil(c, rng)
        )
        return cls.fit_reviewers(parts, net, crops, validation, seed)

    @classmethod
    def fit_reviewers(cls, parts, net, crops, validation, seed):
        healthy = scores(net, crops + validation)
        edits, targets = simulated(net, validation, seed + 4000)
        return cls.calibrate(parts, net, healthy, edits, targets, seed)

    @classmethod
    def calibrate(cls, parts, net, healthy, edits, targets, seed):
        reviewers = [
            train(np.maximum(healthy, 0), np.maximum(edits, 0), seed + i)
            for i in range(3)
        ]
        level = max(range(-2, 5), key=lambda u: level_score(edits, targets, u))
        return cls(
            parts,
            net,
            reviewers,
            max(map(peak, healthy)),
            max(review(reviewers, healthy)),
            level,
        )

    def patches(self, z, w, value):
        if peak(z) > self.peak_limit:
            yield "peak", outline(z, self.level, w)
        if value > self.limit:
            yield "fixed", outline(z, 0, w)
            yield "joint", outline(z, self.level, w)

    def decisions(self, fields):
        return review(self.reviewers, fields)

    def options(self, image, prior):
        out = dict.fromkeys(self.methods, prior)
        if prior.any():
            return out
        crops = [crop for _, row in groups(image, self.parts) for crop in row]
        if not crops:
            return out
        fields = surface.response(self.net, crops)
        for (x, y, w, _), z, value in zip(
            crops, fields, self.decisions(fields), strict=True
        ):
            for name, m in self.patches(z, w, value):
                if out[name] is prior:
                    out[name] = prior.copy()
                out[name][y : y + w, x : x + w] |= m
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
