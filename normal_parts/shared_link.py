"""Predict paired body widths and link coverage from healthy link appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_pairspan as span


@dataclass
class Profile:
    color: np.ndarray
    widths: np.ndarray
    coverage: float
    origin: np.ndarray
    axes: np.ndarray
    length: float
    pixels: np.ndarray
    textured: bool
    exits: np.ndarray

    def gap(self):
        return abs(self.exits[0] - self.exits[1])


def profile(pair, image):
    points = pair.points(image)
    if len(points) != 2:
        return None
    p = points * image.shape[1] / 160
    d = np.linalg.norm(p[1] - p[0])
    u = (p[1] - p[0]) / d
    axes = np.array([u, [-u[1], u[0]]])
    y, x = np.nonzero(image.max(2) - image.min(2) > pair.level * 0.74)
    a, b = ((np.c_[x, y] - p[0]) @ axes.T).T
    middle = (a > 0.28 * d) & (a < 0.72 * d)
    widths = []
    for end in (0, d):
        side = b[abs(a - end) < 0.085 * d]
        if not len(side):
            return None
        widths.append(np.ptp(np.percentile(side, [1, 99])))
    color = np.median(image[y[middle], x[middle]], 0) if middle.any() else np.zeros(3)
    inside = (a > 0.1 * d) & (a < 0.9 * d)
    # Compare texture across the middle with the surrounding surface.
    textured = False
    if middle.sum() < d:
        offset = np.arange(-int(0.65 * max(widths)), int(0.65 * max(widths)) + 1)
        coords = (
            p.mean(0)
            + offset[:, None, None] * axes[1]
            + np.arange(-50, 51)[:, None] * axes[0]
        )
        patch = cv.remap(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            coords.astype("f"),
            None,
            cv.INTER_LINEAR,
        ).astype("f")
        energy = cv.blur((patch[:, 4:] - patch[:, :-4]) ** 2, (95, 5))[:, 48]
        textured = energy.min() > 0.15 * np.median(energy) and energy.min() > 0
    strips = [b[abs(a / d - t) < 0.04] for t in (0.18, 0.82)]
    exits = (
        np.array([np.median(z) for z in strips])
        if all(map(len, strips))
        else np.zeros(2)
    )
    return Profile(
        color,
        np.array(widths),
        middle.sum() / d,
        p[0],
        axes,
        d,
        np.c_[x[inside], y[inside]],
        textured,
        exits,
    )


@dataclass
class Link:
    network: nn.Module
    colors: np.ndarray
    tolerance: np.ndarray
    scale: np.ndarray
    radius: float
    gap_limit: float

    @classmethod
    def learn(cls, pair, images, valid, seed, shuffle=False):
        if pair is None:
            return None
        samples = [profile(pair, image) for image in [*images, *valid]]
        if any(s is None or s.coverage < 1 for s in samples):
            return None
        values = np.array([[s.widths.mean(), s.coverage] for s in samples])
        n = len(images)
        scale = values[:n].mean(0)
        colors = np.stack([s.color for s in samples])
        x = torch.tensor(colors / colors.max(1, keepdims=True), dtype=torch.float32)
        y = torch.tensor(values / scale, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 2))
            opt = torch.optim.Adam(net.parameters(), lr=0.015)
            target = y[:n]
            if shuffle:
                target = target[torch.randperm(n)]
            for _ in range(500):
                loss = (net(x[:n]) - target).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        pred = net(x).detach().numpy() * scale
        err = np.array(
            [
                [max(abs(s.widths - w)), abs(s.coverage - c)]
                for s, (w, c) in zip(samples, pred)
            ]
        )
        tol = np.maximum(2 * err.max(0), scale * 0.15)
        radius = np.linalg.norm(colors[n:, None] - colors[:n], axis=2).min(1).max() * 2
        return cls(
            net.eval(), colors[:n], tol, scale, radius, max(s.gap() for s in samples)
        )

    @torch.no_grad()
    def options(self, s, prior):
        masks = dict.fromkeys(
            ("prior", "width", "surplus", "bridge", "aligned", "complete"), prior
        )
        if s is None or prior.all():
            return masks
        if s.textured:
            mask = np.zeros(prior.shape, np.uint8)
            box = np.array(
                [
                    [a, b * s.widths[i] / 2]
                    for i, a, b in [
                        (0, 0, -1),
                        (1, s.length, -1),
                        (1, s.length, 1),
                        (0, 0, 1),
                    ]
                ]
            )
            cv.fillConvexPoly(mask, np.rint(box @ s.axes + s.origin).astype("i"), 1)
            masks["complete"] = mask.astype(bool)
            masks["aligned"] = masks["bridge"] = masks["complete"]
            return masks
        if np.linalg.norm(self.colors - s.color, axis=1).min() > self.radius:
            return masks
        w, c = (
            self.network(
                torch.tensor(s.color / max(1, s.color.max()), dtype=torch.float32)
            ).numpy()
            * self.scale
        )
        mismatch = abs(s.widths - w) > self.tolerance[0]
        surplus = s.coverage > c + self.tolerance[1]
        if not mismatch.any() and not surplus:
            if s.gap() > self.gap_limit:
                lo, hi = sorted(s.exits)
                box = np.array(
                    [
                        [a, b]
                        for a, b in [(0, lo), (s.length, lo), (s.length, hi), (0, hi)]
                    ]
                )
                mask = np.zeros(prior.shape, np.uint8)
                cv.fillConvexPoly(mask, np.rint(box @ s.axes + s.origin).astype("i"), 1)
                mask[s.pixels[:, 1], s.pixels[:, 0]] = 1
                masks["complete"] = masks["aligned"] = mask.astype(bool)
            elif (
                abs(s.coverage - c) <= self.tolerance[1]
                and prior.sum() > 2 * self.scale[0] ** 2
            ):
                masks["complete"] = np.zeros_like(prior)
            return masks
        mask = np.zeros(prior.shape, np.uint8)
        mask[s.pixels[:, 1], s.pixels[:, 0]] = 1
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
        mask = cv.dilate(mask, np.ones((3, 3), "B"))
        for i in np.flatnonzero(mismatch):
            lo, hi = sorted([w / 2, s.widths[i] / 2])
            for sign in (-1, 1):
                box = np.array(
                    [
                        [a, b * sign]
                        for a, b in [(-0.5, lo), (0.5, lo), (0.5, hi), (-0.5, hi)]
                    ]
                )
                box[:, 0] = box[:, 0] * self.scale[0] + s.length * i
                cv.fillConvexPoly(mask, np.rint(box @ s.axes + s.origin).astype("i"), 1)
        masks["complete"] = mask.astype(bool)
        masks["aligned"] = masks["bridge"] = masks["surplus"] = masks["complete"]
        if mismatch.any():
            masks["width"] = masks["complete"]
        return masks


@dataclass
class Inspector:
    base: span.Inspector
    link: Link | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = span.Inspector.learn(sources, images, valid, seed)
        return cls(base, Link.learn(base.pair, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.link is None
            else self.link.options(profile(self.base.pair, image), prior)["complete"]
        )
