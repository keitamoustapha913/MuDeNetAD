"""Recover shallow losses on repeatable bright margins, including clipped objects."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_repeat_mark as previous


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def profile(g, k, cut):
    view = np.rot90(g, k)
    return (view > cut).argmax(0).astype("f")


def stable(z):
    typical = np.median(z, axis=0)
    interior = (typical > 3) & (z.std(0) < 1.5)
    n = len(interior)
    if interior[n // 5 : n - n // 5].mean() < 0.9:
        return None
    return interior & (np.ptp(z, axis=0) < 10) & (typical < n / 10)


def inputs(z):
    a = np.pad(z, 60, mode="edge")
    return (
        np.stack(
            [
                z,
                *[
                    z - (a[60 - w : -60 - w] + a[60 + w : len(a) - 60 + w]) * 0.5
                    for w in [3, 12, 30, 60]
                ],
            ]
        )
        / 10
    )


@torch.random.fork_rng(devices=[])
def train(rows, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = []
    y = []
    for row in rows:
        for i in range(4):
            width = rng.uniform(16, 144)
            peak = rng.uniform(0.05, 0.95)
            t = (np.arange(len(row)) - rng.integers(len(row))) / width + 0.5
            height = rng.uniform(4, 22) if i else 0
            loss = (
                height * np.maximum(0, np.minimum(t / peak, (1 - t) / (1 - peak)))
            ).astype("f")
            start = rng.integers(len(row) - 191)
            x.append(inputs(row + loss)[:, start : start + 192])
            y.append(loss[start : start + 192] / 10)
    x = torch.from_numpy(np.stack(x))
    y = torch.from_numpy(np.stack(y))
    net = nn.Sequential(
        nn.Conv1d(5, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 16, 5, padding=8, dilation=4),
        nn.SiLU(),
        nn.Conv1d(16, 1, 5, padding=16, dilation=8),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(300):
        idx = torch.randint(len(y), (24,))
        loss = (net(x[idx])[:, 0] - y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class Side:
    rot: int
    cut: float
    median: np.ndarray
    support: np.ndarray

    def residual(self, z):
        delta = z - self.median
        return np.where(self.support, delta - np.median(delta[self.support]), 0).astype(
            "f"
        )


def outline(shape, k, z, signal, limit):
    mask = np.rot90(np.zeros(shape, bool), k)
    _, labels = cv.connectedComponents((signal > 1).astype("B")[None])
    good = np.unique(labels[0, signal > limit])
    ids = np.flatnonzero(np.isin(labels[0], good[good > 0]))
    for j in ids:
        mask[max(0, round(float(z[j] - signal[j])) - 1) : int(z[j]) + 1, j] = True
    return np.rot90(mask, -k)


@torch.no_grad()
def predict(net, row):
    return net(torch.from_numpy(inputs(row))[None])[0, 0].numpy() * 10


def confirmed(direct, learned):
    """Retain only individual measured gaps supported by the learned reconstruction."""
    _, labels = cv.connectedComponents(direct.astype("B"))
    ids = np.unique(labels[learned])
    return np.isin(labels, ids[ids > 0])


KERNEL = np.ones((7, 7), "B")


def narrow(g):
    return cv.blur(cv.morphologyEx(g.astype("f"), cv.MORPH_BLACKHAT, KERNEL), (3, 3))


@dataclass
class Surface:
    region: np.ndarray
    cut: float
    limit: float

    def support(self, g):
        return self.region & (cv.blur(g.astype("f"), (7, 7)) > 1.2 * self.cut)

    @classmethod
    def learn(cls, data, valid, cut):
        lowest = data.min(0)
        for im in valid:
            np.minimum(lowest, gray(im), out=lowest)
        region = cv.erode((lowest > cut).astype("B"), KERNEL) > 0
        if not region.any():
            return None
        obj = cls(region, cut, 0)
        for g in [*data, *map(gray, valid)]:
            obj.limit = max(obj.limit, float(narrow(g)[obj.support(g)].max(initial=0)))
        obj.limit = float(np.ceil(obj.limit))
        return obj if obj.limit > 0 else None

    def detect(self, g):
        h = narrow(g)
        seed = (h > self.limit) & self.support(g)
        if not seed.any():
            return seed
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            ((h > self.limit / 4) & self.region).astype("B")
        )
        ids = np.unique(labels[seed])
        sizes = stats[ids, cv.CC_STAT_AREA]
        ids = ids[(ids > 0) & (sizes >= KERNEL.size / 2) & (sizes <= 9 * KERNEL.size)]
        core = np.isin(labels, ids)
        return (
            cv.dilate(
                core.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
            )
            > 0
        )


@dataclass
class Trim:
    sides: list
    net: nn.Module
    limits: np.ndarray
    surface: Surface | None

    @classmethod
    def learn(cls, images, valid, seed):
        if not len(images) or not len(valid) or min(images[0].shape[:2]) < 192:
            return None
        data = np.stack([gray(im) for im in images])
        cut = cv.threshold(data.mean(0).astype("B"), 0, 255, cv.THRESH_OTSU)[0]
        sides = []
        training = []
        for k in range(4):
            z = np.stack([profile(g, k, cut) for g in data])
            support = stable(z)
            if support is not None:
                support &= (
                    np.ptp(
                        np.vstack([z, *[profile(gray(im), k, cut) for im in valid]]),
                        axis=0,
                    )
                    < 10
                )
            if support is None or support.sum() < 192:
                continue
            side = Side(k, cut, np.median(z, 0), support)
            sides.append(side)
            training.extend(side.residual(row) for row in z)
        if len(sides) < 3:
            return None
        net = train(training, seed)
        limits = np.zeros(2)
        for row in [
            *training,
            *[
                side.residual(profile(gray(im), side.rot, cut))
                for im in valid
                for side in sides
            ],
        ]:
            limits = np.maximum(limits, [row.max(), predict(net, row).max()])
        return cls(
            sides, net, np.maximum(np.ceil(limits), 2), Surface.learn(data, valid, cut)
        )

    def options(self, image, prior):
        out = dict.fromkeys(
            ("prior", "median", "neural", "agreement", "interior", "joint"), prior
        )
        if prior.any():
            return out
        g = gray(image)
        direct = prior.copy()
        learned = prior.copy()
        for side in self.sides:
            z = profile(g, side.rot, side.cut)
            row = side.residual(z)
            p = predict(self.net, row) * side.support
            direct |= outline(g.shape, side.rot, z, row, self.limits[0])
            learned |= outline(g.shape, side.rot, z, p, self.limits[1])
        agreement = confirmed(direct, learned)
        interior = self.surface.detect(g) if self.surface is not None else prior
        out.update(
            median=direct,
            neural=learned,
            agreement=agreement,
            interior=interior,
            joint=agreement | interior,
        )
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    trim: Trim | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Trim.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.trim is None else self.trim.options(image, prior)["joint"]
