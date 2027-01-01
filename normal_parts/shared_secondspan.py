"""Estimate evidence for another part after explaining the strongest span."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_lengths as sl
from . import shared_roaming as roaming


def texture(im, scale):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f") / 128
    feats = []
    prev = g
    for sigma in [0.8, 1.5, 3, 6]:
        a = cv.GaussianBlur(g, (0, 0), sigma)
        d = (a - prev) * 10
        prev = a
        for k in [9, 21]:
            feats.append(cv.blur(abs(d), (k, k))[::scale, ::scale])
        gx = cv.Sobel(d, cv.CV_32F, 1, 0)
        gy = cv.Sobel(d, cv.CV_32F, 0, 1)
        s, t, u = [
            cv.blur(v, (15, 15))[::scale, ::scale] for v in [gx * gx, gy * gy, gx * gy]
        ]
        feats.append(np.sqrt((s - t) ** 2 + 4 * u**2) / (s + t + 1e-5))
    return np.stack(feats, 2)


@torch.random.fork_rng(devices=[])
def train(features, labs, area, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(features.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    x = torch.tensor(
        np.stack(
            [a[area > 0] for a, l in zip(features, labs, strict=True) if l is not None]
        )
    )
    y = torch.tensor(
        np.stack([l[area > 0] for l in labs if l is not None]), dtype=torch.float32
    )
    for i in range(250):
        ids = torch.randint(len(y), (6,))
        idx = torch.randint(x.shape[1], (1024,))
        z = net(x[ids[:, None], idx]).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(z, y[ids[:, None], idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def infer(net, features, area):
    with torch.no_grad():
        return (
            torch.cat(
                [net(a).sigmoid()[:, :, :, 0] for a in torch.tensor(features).split(8)]
            ).numpy()
            * area
        )


def remaining(mass, length, width, scale):
    h, w = mass.shape
    best = 0
    side = int(np.ceil(np.hypot(w, h)))
    for ang in range(0, 180, 10):
        mat = cv.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        mat[:, 2] += [(side - w) / 2, (side - h) / 2]
        a = cv.warpAffine(mass, mat, (side, side))
        val = cv.boxFilter(
            a,
            -1,
            (round(length / scale) + 2, round(width / scale) + 2),
            normalize=False,
            borderType=cv.BORDER_CONSTANT,
        ).max()
        best = max(val, best)
    return float(max(0, mass.sum() - best))


def exclude(mass, centers, radius):
    y, x = np.indices(mass.shape)
    d2 = (centers[:, 0, None, None] - y) ** 2 + (centers[:, 1, None, None] - x) ** 2
    return mass * (d2.min(0) > radius**2)


def pseudo(image, centers, model, scale):
    raw = sl.residual(image, centers, model.model, model.background, model.area)
    pairs = sl.members(sl.proposals(raw), model.sizes)
    if sorted(j for j, r in pairs) != [0, 1]:
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    _, offsets = model.matches(gray, pairs)
    masks = [
        sl.paint(gray.shape, [row], [model.lengths[j]], model.width / 3, [offset], True)
        for (j, row), offset in zip(pairs, offsets, strict=True)
    ]
    return np.stack(masks).any(0)[::scale, ::scale]


@dataclass
class Remainder:
    lengths: sl.Lengths
    net: nn.Module
    scale: int
    floors: np.ndarray

    def scores(self, field, centers):
        model = self.lengths
        clean = exclude(field, centers, len(model.model.types.moving.template) / 2)
        args = max(model.lengths), model.width, self.scale
        return np.array(
            [field.sum(), remaining(field**2, *args), remaining(clean**2, *args)]
        )

    @classmethod
    def learn(cls, model, images, valid, seed):
        if model is None or not len(valid):
            return None
        shape = model.background.shape
        scale = max(1, round(shape[1] / model.area.shape[1]))
        if shape != tuple(s * scale for s in model.area.shape):
            return None
        moving = model.model.types.moving
        refs = [*images, *valid]
        _, centers = roaming.dense(
            moving.net, list(map(roaming.thumb, refs)), moving.template
        )
        centers = centers[:, : moving.count]
        labels = [
            pseudo(im, c, model, scale)
            for im, c in zip(images, centers[: len(images)], strict=True)
        ]
        if not any(a is not None for a in labels):
            return None
        inputs = np.stack([texture(im, scale) for im in refs])
        net = train(inputs[: len(images)], labels, model.area, seed)
        result = cls(model, net, scale, np.zeros(3))
        fields = infer(net, inputs, model.area)
        result.floors = np.min(
            [result.scores(field, c) for field, c in zip(fields, centers, strict=True)],
            axis=0,
        )
        return result

    def options(self, image):
        moving = self.lengths.model.types.moving
        _, centers = roaming.dense(moving.net, [roaming.thumb(image)], moving.template)
        field = infer(self.net, texture(image, self.scale)[None], self.lengths.area)[0]
        scores = self.scores(field, centers[0, : moving.count])
        region = (
            cv.resize(
                self.lengths.area, image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        empty = np.zeros_like(region)
        checks = [
            scores[0] < self.floors[0],
            scores[1] < self.floors[1] / 3,
            scores[2] < self.floors[2],
            scores[2] < self.floors[2] / 2,
            scores[2] < self.floors[2] / 3,
        ]
        return tuple(region if trigger else empty for trigger in checks)

    def predict(self, image):
        return self.options(image)[-1]


@dataclass
class Inspector:
    base: sl.Inspector
    remainder: Remainder | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = sl.Inspector.learn(sources, images, valid, seed)
        return cls(base, Remainder.learn(base.lengths, images, valid, seed))

    def predict(self, image):
        mask = self.base.predict(image)
        return mask if self.remainder is None else mask | self.remainder.predict(image)
