"""Learn the extent of disruptions between recurring items from simulated inserts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_loose_patch as base
from .shared_gap import Gaps, Reference, fields, outlines

LEVELS = np.arange(1, 10) * 0.1


def edit(im, gap, radius, rng):
    """Place a translucent rectangle or ellipse with two shaded rims."""
    pts = np.argwhere(gap)
    if not len(pts):
        return None
    y, x = pts[rng.integers(len(pts))]
    mask = np.zeros(gap.shape, "B")
    axes = tuple(
        np.maximum(1, (radius * rng.uniform([0.25, 0.4], [1.35, 3.2])).astype(int))
    )
    angle = rng.uniform(0, 180)
    if rng.random() < 0.5:
        cv.ellipse(mask, (int(x), int(y)), axes, angle, 0, 360, 1, -1)
    else:
        corners = cv.boxPoints(
            ((float(x), float(y)), tuple(map(float, np.multiply(axes, 2))), angle)
        )
        cv.fillConvexPoly(mask, corners.astype("i"), 1)
    inside = cv.distanceTransform(mask, cv.DIST_L2, 5)
    level = mask * rng.uniform(-22, 12)
    for d in [0, rng.uniform(3, 10)]:
        level += (
            (abs(inside - 1 - d) < rng.uniform(0.7, 1.8))
            * rng.choice([-1, 1])
            * rng.uniform(14, 65)
            * mask
        )
    shift = cv.GaussianBlur(level.astype("f"), (0, 0), rng.uniform(0.5, 1.6))
    truth = gap & (mask > 0)
    out = im.copy()
    out[truth] = np.clip(im[truth] + shift[truth, None], 0, 255)
    return out, truth


def features(strength, gap, radius, *, seed=None):
    """Describe each candidate pixel relative to warnings and gap boundaries."""
    if seed is None:
        seed = strength > 1
    if not seed.any():
        return None
    distance = cv.distanceTransform((~seed).astype("B"), cv.DIST_L2, 5)
    depth = cv.distanceTransform(gap.astype("B"), cv.DIST_L2, 5)
    area = (distance < radius * 2) & gap
    y, x = np.where(area)
    coords = np.argwhere(seed)
    center = coords.mean(0)
    spread = np.sqrt(coords.var(0).sum())
    columns = [
        distance[area] / radius,
        depth[area] / radius,
        strength[area],
        np.hypot(y - center[0], x - center[1]) / radius,
        np.full(len(y), spread / radius),
    ]
    for field in [strength, seed.astype("f")]:
        for scale in [0.25, 0.5, 1, 2]:
            k = 2 * round(radius * scale) + 1
            columns.append(cv.blur(field, (k, k))[area])
    return area, np.stack(columns, 1).astype("f")


def samples(ref, images, rng):
    """Train and calibrate only on simulated edits that trigger the gap check."""
    for im in images:
        _, gap, _ = fields(im, ref.zone)
        for _ in range(2):
            pair = edit(im, gap, ref.radius, rng)
            if pair is None:
                continue
            out, truth = pair
            signals, m, _ = fields(out, ref.zone)
            z = signals / ref.limits[:, None, None]
            if not (z.min(0) > 1).any():
                continue
            p, a = features(z.max(0), m, ref.radius)
            yield a, truth[p], truth.sum()


@torch.random.fork_rng(devices=[])
def train(ref, images, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for x, y, _ in samples(ref, images, rng):
        ids = rng.integers(len(x), size=1024)
        rows.append(np.column_stack([x[ids], y[ids]]))
    if not rows:
        return None
    x = torch.from_numpy(np.concatenate(rows))
    net = nn.Sequential(
        nn.Linear(x.shape[1] - 1, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(600):
        b = x[torch.randint(len(x), (1024,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(b[:, :-1])[:, 0], b[:, -1]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def probs(net, x):
    return net(torch.from_numpy(x))[:, 0].sigmoid().numpy()


def calibrate(net, ref, valid, seed):
    """Select the best mean Dice, counting the entire simulated target."""
    scores = []
    for x, y, n in samples(ref, valid, np.random.default_rng(seed + 1)):
        prob = probs(net, x)
        scores.append(
            [
                200 * ((prob > level) & y).sum() / ((prob > level).sum() + n)
                for level in LEVELS
            ]
        )
    if not scores:
        return None
    return LEVELS[np.mean(scores, axis=0).argmax()]


@dataclass
class Extent:
    reference: Reference
    net: nn.Module | None
    cutoff: float | None

    @classmethod
    def learn(cls, ref, images, valid, seed):
        net = train(ref, images, seed)
        cutoff = None if net is None else calibrate(net, ref, valid, seed)
        return cls(ref, net, cutoff)

    def options(self, image):
        ref = self.reference
        signals, gap, _ = fields(image, ref.zone)
        excess = signals > ref.limits[:, None, None]
        masks = outlines(excess, gap, ref.radius)
        adaptive = masks["joint"]
        results = {
            "fixed": masks["fixed"],
            "adaptive": adaptive,
            "half": adaptive,
            "joint": adaptive,
        }
        if not adaptive.any() or self.cutoff is None or self.net is None:
            return results
        area, x = features(
            (signals / ref.limits[:, None, None]).max(0), gap, ref.radius
        )
        prob = probs(self.net, x)
        for name, cutoff in [("half", 0.5), ("joint", self.cutoff)]:
            prediction = np.zeros_like(gap)
            prediction[area] = prob > cutoff
            if prediction.any():
                results[name] = prediction
        return results


@dataclass
class LearnedGaps:
    models: list[Extent]

    @classmethod
    def learn(cls, images, valid, seed):
        gaps = Gaps.learn(images, valid, seed)
        if gaps is None:
            return None
        return cls([Extent.learn(ref, images, valid, seed) for ref in gaps.refs])

    def options(self, image, prior):
        results = dict.fromkeys(("prior", "fixed", "adaptive", "half", "joint"), prior)
        if not prior.any():
            for model in self.models:
                for name, mask in model.options(image).items():
                    results[name] = results[name] | mask
        return results


@dataclass
class Inspector:
    base: base.Inspector
    gaps: LearnedGaps | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            base.Inspector.learn(sources, images, valid, seed),
            LearnedGaps.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.gaps is None else self.gaps.options(image, prior)["joint"]
