"""Learn to distinguish a loose fragment from the intact link beside it."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_quorum as previous
from .shared_conduit import Conduit, observe


def segments(image, conduit):
    obs = observe(image, conduit.pair)
    if obs is None:
        return []
    color, _, p = obs
    if np.linalg.norm(conduit.colors - color, axis=1).min() > conduit.limit:
        return []
    direction = p[1] - p[0]
    distance = np.linalg.norm(direction)
    u = direction / distance
    axes = np.stack([u, [-u[1], u[0]]])
    near = cv.inRange(image, color - 55, color + 55)
    near = cv.morphologyEx(near, cv.MORPH_OPEN, np.ones((3, 3), "B"))
    _, labels, stats, _ = cv.connectedComponentsWithStats(near)
    parts = []
    for j in np.flatnonzero(stats[1:, 4] >= 4 * conduit.radius**2) + 1:
        mask = labels == j
        y, x = np.where(mask)
        a, b = ((np.c_[x, y] - p[0]) @ axes.T).T
        lo, hi = np.percentile(a, [1, 99]) / distance
        if lo > 0.83 or hi < 0.17 or b.std() > 2 * conduit.radius:
            continue
        parts.append(((lo, hi), mask))
    return sorted(parts, key=lambda t: -int(t[1].sum()))


def traits(parts):
    """Measure each interval relative to its neighbors in the pair's frame."""
    rows = []
    for j, (lo, hi) in enumerate(parts):
        span = max(0.001, hi - lo)
        others = parts[:j] + parts[j + 1 :]
        overlap = max([0] + [min(b, hi) - max(a, lo) for a, b in others])
        rows.append(
            [
                min(lo, 1 - hi),
                span,
                overlap / span,
                max([0] + [b - a for a, b in others]) - span,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)


def examples(bank, seed):
    rng = np.random.default_rng(seed)
    for parts in bank:
        if not parts:
            continue
        yield traits(parts), [0] * len(parts)
        lo, hi = max(parts, key=lambda p: p[1] - p[0])
        for _ in range(8):
            a, b = sorted(rng.uniform(0.05, 0.95, 2))
            if b - a < 0.1:
                continue
            crop = (lo + a * (hi - lo), lo + b * (hi - lo))
            yield traits(parts + [crop]), [0] * len(parts) + [1]
        # An additional complete link is a separate inventory question.
        yield traits(parts + [(lo, hi)]), [0] * (len(parts) + 1)


@dataclass
class Strands:
    conduit: Conduit
    net: nn.Module
    limit: float

    @classmethod
    def learn(cls, conduit, images, valid, seed):
        if conduit is None or not len(valid):
            return None

        def spans(im):
            return [s for s, _ in segments(im, conduit)]

        samples = list(examples([spans(im) for im in images], seed))
        if not samples or not any(any(y) for _, y in samples):
            return None
        x = torch.cat([t for t, _ in samples])
        y = torch.tensor(
            [v for _, labels in samples for v in labels], dtype=torch.float32
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.Adam(net.parameters(), lr=0.025)
            for _ in range(250):
                loss = nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y)
                opt.zero_grad()
                loss.backward()
                opt.step()
        held = torch.cat([traits(spans(im)) for im in valid])
        if not len(held):
            return None
        return cls(conduit, net.eval(), max(0.0, net(held).detach().max().item()))

    @torch.no_grad()
    def options(self, image, prior):
        result = dict.fromkeys(("prior", "overlap", "raw", "complete"), prior)
        parts = segments(image, self.conduit)
        if len(parts) < 2 or prior.all():
            return result
        x = traits([s for s, _ in parts])

        def outline(mask):
            return cv.dilate(mask.astype("B"), np.ones((3, 3), "B")) > 0

        # Compare with simply selecting the shorter overlapping interval.
        for j, (_, mask) in enumerate(parts):
            if x[j, 2] > 0.5 and x[j, 3] > 0:
                result["overlap"] = outline(mask)
                break
        scores = self.net(x)[:, 0]
        if scores.max().item() > self.limit:
            raw = parts[int(scores.argmax())][1]
            result["raw"] = raw
            result["complete"] = outline(raw)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    strands: Strands | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        conduit = base.base.base.base.conduit if base.review is not None else None
        return cls(base, Strands.learn(conduit, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.strands is None
            else self.strands.options(image, prior)["complete"]
        )
