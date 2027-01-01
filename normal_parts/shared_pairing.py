"""Learn which terminal appearances recur together in moving pairs."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_roles as roles
from . import shared_shortfall as previous


@dataclass
class Shaft:
    center: np.ndarray
    axis: np.ndarray
    extension: np.ndarray
    band: int
    features: np.ndarray


def scan(gray, r, scale, ends):
    q, axis = r[:2]

    a = np.arctan2(axis[1], axis[0]) + np.deg2rad(np.arange(-15, 16))
    u = np.c_[np.cos(a), np.sin(a)]
    v = np.c_[-u[:, 1], u[:, 0]]
    coords = (
        q
        + scale * np.arange(12, 172)[None, None, :, None] * u[:, None, None, :]
        + scale * np.arange(-16, 17, 2)[None, :, None, None] * v[:, None, None, :]
    )
    mats = (
        cv.remap(gray, coords.reshape(-1, 160, 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(len(a), 17, 160)
        .astype("f")
    )
    line = mats[:, 5:12].mean(1)
    shaft = line[:, 10:74]
    amp = np.abs(np.fft.rfft((shaft - shaft.mean(1, keepdims=True)) * np.hanning(64)))
    val = amp[:, 8:24].max(1)
    side = mats[:, [0, 1, -1, -2], 10:74].mean((1, 2))
    bright = shaft.mean(1) - side
    delta = mats[:, :, 10:83:2]
    middle = delta[:, 5:12].mean(1)
    left = delta[:, :3].mean(1)
    right = delta[:, -3:].mean(1)
    symmetry = np.minimum(middle - left, middle - right).clip(-40, 80).mean(1)
    k = (symmetry + bright * 0.3 + val * 0.05).argmax()

    def strength(area):
        block = mats[:, :, area]
        # preserve the axis of threads via parallel measurements across shaft
        zz = block[:, 3:14]
        fft = np.abs(
            np.fft.rfft((zz - zz.mean(2, keepdims=True)) * np.hanning(40), axis=2)
        )
        power = fft[:, :, 8:11].max(2)
        bright = zz.mean(1)
        sides = block[:, [0, 1, -1, -2]].mean(1)
        return (
            power.mean(1),
            power.mean(1) / (np.linalg.norm(fft, axis=2).mean(1) + 1),
            bright.mean(1),
            np.clip(bright - sides, -50, 80).mean(1),
        )

    main = strength(slice(30, 70))
    start = round(np.mean(ends)) - 32
    tail = strength(slice(start, start + 40))
    j = (tail[0] * tail[1] + 0.3 * tail[3] + 0.15 * symmetry).argmax()

    x = np.array([a[k] for a in main] + [a[j] for a in tail])
    desc = np.r_[x[4:], x[4] / (x[0] + 10), x[6] / (x[2] + 1)].astype("f")
    return Shaft(q, u[k], u[j], int(amp[k, 8:24].argmax() + 8), desc)


def extract(image, p, model):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    rows = previous.independent(image, p, model.grid, model.scale)
    return [
        scan(gray, r, model.scale, model.ends)
        for r in rows
        if r[2] > 0.75 and r[3] > 35
    ]


def eligible(rows, band, scale):
    if len(rows) != 2 or any(abs(r.band - band) > 1 for r in rows):
        return False
    a, b = [r.center + scale * np.arange(20, 91, 5)[:, None] * r.axis for r in rows]
    return (np.linalg.norm(a[:, None] - b, axis=-1).min(1) < 18 * scale).mean() < 0.25


def paint(rows, shape, model):
    m = np.zeros(shape, "B")
    start, end = model.ends
    for r in rows:
        u = r.extension if r.features[1] > 0.2 else r.axis
        v = np.array([-u[1], u[0]])
        points = [
            r.center + model.scale * (x * u + y * v)
            for x, y in [(start, -12), (end, -12), (end, 12), (start, 12)]
        ]
        cv.fillConvexPoly(m, np.rint(points).astype("i"), 1)
    return m > 0


@torch.no_grad()
def agreement(model, pair):
    """Positive only when both items are assigned the same role."""
    net, mean, std = model
    logits = net[:-1]((torch.tensor(pair) - mean) / std)
    margin = logits[:, 1] - logits[:, 0]
    return float(margin.abs().min() * margin.prod().sign())


@dataclass
class Pairing:
    model: previous.Shortfall
    band: int
    net: tuple
    limit: float
    split: float
    samples: int

    @classmethod
    def learn(cls, model, images, valid, seed):
        if model is None or not len(images) or not len(valid):
            return None
        bank = [*images, *valid]
        maps = previous.dense.predict_maps(
            model.residue.net, [previous.dense.channels(im) for im in bank]
        )
        groups = [extract(im, p, model) for im, p in zip(bank, maps, strict=True)]
        counts = Counter(r.band for g in groups[: len(images)] for r in g)
        if not counts:
            return None
        band = counts.most_common(1)[0][0]

        def pairs(gs):
            return [
                np.stack([r.features for r in g])
                for g in gs
                if eligible(g, band, model.scale)
            ]

        train = pairs(groups[: len(images)])
        held = pairs(groups[len(images) :])
        if len(train) < 8 or not held:
            return None
        x = np.stack(train)
        net = roles.partition(x, 2, seed)
        limit = max([0.0] + [agreement(net, pair) for pair in train + held])
        # Simple control splits the two ordered texture strengths at their midpoint.
        split = float(np.median(np.sort(x[:, :, 1], axis=1), axis=0).mean())
        return cls(model, band, net, limit, split, len(train))

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "texture", "loose", "complete"), prior)
        if prior.any():
            return result
        p = previous.dense.predict_maps(
            self.model.residue.net, [previous.dense.channels(image)]
        )[0]
        rows = extract(image, p, self.model)
        if not eligible(rows, self.band, self.model.scale):
            return result
        x = np.stack([r.features for r in rows])
        m = paint(rows, prior.shape, self.model)
        if np.prod(x[:, 1] - self.split) > 0:
            result["texture"] = m
        score = agreement(self.net, x)
        if score > self.limit:
            result["loose"] = m
        if score > max(self.limit, np.log(999)):
            result["complete"] = m
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    pairing: Pairing | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Pairing.learn(base.shortfall, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.pairing is None
            else self.pairing.options(image, prior)["complete"]
        )
