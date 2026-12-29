"""Recover separate boundaries of adjacent compact shapes in an edge warning."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_arc_gap import polar
from .site_arc_search import peak
from .site_partial_component import candidates


def gradient(rows):
    return np.abs(np.diff(rows, axis=-1)).mean(axis=-2)


def fit_boundary(profiles, seed, steps=250):
    from torch import nn

    y = np.median(profiles, axis=(0, 1))
    edge = int(np.argmax(-np.diff(y)))
    if edge < len(y) // 2 or round(edge * 1.45) >= len(y) - 1:
        return None
    samples = torch.tensor(gradient(profiles))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(1, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(12, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(12, 1, 3, padding=1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        t = torch.arange(samples.shape[-1])
        for _ in range(steps):
            z = samples[torch.randint(len(samples), (32,))]
            scale = torch.rand(32, 1) * 0.7 + 0.75
            pos = t / scale
            idx = pos.long().clamp(max=len(t) - 2)
            v = z.gather(1, idx) + (z.gather(1, idx + 1) - z.gather(1, idx)) * (
                pos - idx
            ).clamp(max=1)
            v = v * (0.25 + torch.rand(32, 1)) + torch.rand_like(v) * 2
            logits = net(torch.log1p(v)[:, None])[:, 0]
            target = (edge * scale).round().long().ravel()
            loss = nn.functional.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), edge + 1


@torch.no_grad()
def radii(net, rows, start):
    logit = net(torch.tensor(np.log1p(gradient(rows)))[:, None])[:, 0]
    return logit[:, start:].argmax(1).numpy() + start + 1


def outline(prior, points, sizes):
    span = np.linalg.norm(points[1] - points[0])
    if not max(sizes) < span <= sum(sizes) or min(sizes) < 0.8 * max(sizes):
        return prior
    out = np.zeros_like(prior, dtype="B")
    for center, radius in zip(points, sizes, strict=True):
        cv.circle(out, tuple(center), int(radius), 1, -1)
    mask = out > 0
    if (mask & prior).sum() < mask.sum() * 2 / 3:
        return prior
    return mask


@dataclass
class PairedBoundary:
    net: torch.nn.Module
    edge: int
    radius: int
    width: int

    @classmethod
    def learn(cls, compact, train, seed):
        radius = compact.population.radius
        width = round(len(compact.pattern) * 1.6)
        if radius <= 0 or width // 2 <= 2 * radius + 1 or not len(train):
            return None
        rows = []
        for im in train:
            pts, _ = candidates(compact, [im])
            rows.append(polar(im, pts[0, : compact.population.count, 1:], width))
        result = fit_boundary(np.concatenate(rows), seed)
        if result is None:
            return None
        return cls(*result, radius, width)

    def predict(self, image, prior):
        if prior.sum() < 2 * np.pi * self.edge**2:
            return prior
        inner = cv.distanceTransform(prior.astype("B"), cv.DIST_L2, 5) > self.radius
        points = []
        strength = []
        for _ in range(2):
            value, c = peak(image, (self.radius, self.radius), points, inner)
            if value <= 0:
                return prior
            points.append(c)
            strength.append(value)
        if min(strength) < 0.75 * max(strength):
            return prior
        points = np.array(points)
        sizes = radii(self.net, polar(image, points, self.width), 2 * self.radius)
        if min(sizes) < 0.75 * self.edge or max(sizes) > 1.45 * self.edge:
            return prior
        return outline(prior, points, sizes)
