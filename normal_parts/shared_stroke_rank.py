"""Learn which connected responses resemble an inserted thin object."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_filaments import Inspector as StrokeInspector
from .shared_filaments import response, threadedit, threadinput
from .shared_occupancy_net import Inspector as Previous


def marks(z):
    n, labels, stats, _ = cv.connectedComponentsWithStats((z > 0).astype("B"))
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8:
            continue
        yy, xx = np.where(labels[y : y + h, x : x + w] == i)
        small, large = np.linalg.eigvalsh(np.cov(xx, yy, bias=True) + np.eye(2) / 12)
        coords = yy + y, xx + x
        v = z[coords]
        yield (
            coords,
            np.log1p(
                [area, small, large, large / small, v.mean(), v.max(), v.sum()]
            ).astype("f"),
        )


def contrast(im, c, v):
    pts = np.stack(c, 1).astype("f") * 2
    s = np.expm1(v[1])
    cov = np.cov(pts.T, bias=True)
    axis = np.linalg.eigh(cov)[1][:, 0]

    def sample(pos):
        return (
            cv.remap(
                im,
                pos[:, 1].astype("f"),
                pos[:, 0].astype("f"),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REFLECT,
            )
            .reshape(-1, 3)
            .astype("f")
        )

    a = sample(pts)
    sides = []
    for w in [2, 4, 8]:
        off = axis * (w * 2 * np.sqrt(s))
        b = sample(pts + off)
        d = sample(pts - off)
        u = b - a
        q = d - a
        delta = np.minimum(np.linalg.norm(u, axis=1), np.linalg.norm(q, axis=1))
        dot = (u * q).sum(1)
        sides.extend(
            [
                delta.mean(),
                np.sqrt(np.mean(np.maximum(dot, 0))),
                np.linalg.norm(((u + q) / 2).mean(0)),
                np.linalg.norm((b - d).mean(0)),
                (dot > 0).mean() * 100,
            ]
        )
    return np.log1p(sides).astype("f")


def describe(image, z):
    return [(c, np.r_[v, contrast(image, c, v)]) for c, v in marks(z)]


@torch.no_grad()
def synth(net, ims, seed):
    rng = np.random.default_rng(seed)
    for im in ims:
        batch = []
        for _ in range(4):
            y, x = rng.integers(np.array(im.shape[:2]) - 96 + 1)
            batch.append(threadedit(im[y : y + 96, x : x + 96], rng))
        maps = net(threadinput([u for u, _ in batch]))[:, 0].numpy()
        for z, (u, m) in zip(maps, batch, strict=True):
            yield describe(u, z), m[::2, ::2] > 0


@dataclass
class Ranker:
    net: nn.Module
    center: torch.Tensor
    scale: torch.Tensor

    @classmethod
    @torch.random.fork_rng(devices=[])
    def fit(cls, rows, seed):
        if not rows:
            return None
        values, labels = zip(*rows, strict=True)
        x = torch.tensor(np.stack(values))
        y = torch.tensor(labels, dtype=torch.float32)
        if y.min() == y.max():
            return None
        center = x.mean(0)
        scale = x.std(0).clamp_min(0.01)
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.size(1), 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(200):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net((x - center) / scale)[:, 0], y
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return cls(net.eval(), center, scale)

    @torch.no_grad()
    def scores(self, values):
        x = torch.tensor(np.stack(values))
        return self.net((x - self.center) / self.scale)[:, 0].numpy()


MODES = ("mass", "narrow", "learned", "joint")


def evidence(model, cs):
    if not cs:
        return np.empty((0, len(MODES)))
    values = [v for _, v in cs]
    raw = np.expm1(np.stack(values))
    prob = 1 / (1 + np.exp(-model.scores(values)))
    mass = raw[:, 6]
    narrow = mass / raw[:, 1]
    return np.column_stack((mass, narrow, prob, prob * narrow))


@dataclass
class Review:
    net: nn.Module
    ranker: Ranker
    limits: np.ndarray

    @classmethod
    def fit(cls, net, pairs, healthy, seed):
        rows = [(v, float(m[c].mean() > 0.5)) for cs, m in pairs for c, v in cs]
        rows.extend((v, 0.0) for cs in healthy[:96] for _, v in cs)
        ranker = Ranker.fit(rows, seed)
        if ranker is None or not any(healthy):
            return None
        limits = np.max([evidence(ranker, cs).max(0) for cs in healthy if cs], 0)
        return cls(net, ranker, limits)

    @classmethod
    def learn(cls, net, images, valid, extra, seed):
        from itertools import chain

        if len(images) < 96 or not len(valid):
            return None
        healthy = [
            describe(im, response(net, im)) for im in chain(images, valid, extra)
        ]
        return cls.fit(net, synth(net, images[:96], seed + 1000), healthy, seed)

    def masks(self, cs, shape):
        out = np.zeros((len(MODES), *shape), bool)
        for (c, _), scores in zip(cs, evidence(self.ranker, cs), strict=True):
            for j in np.flatnonzero(scores > self.limits):
                out[j][c] = True
        return out

    def options(self, image, prior):
        if prior.any():
            return dict.fromkeys(("prior", *MODES), prior)
        z = response(self.net, image)
        masks = self.masks(describe(image, z), z.shape)
        return {
            "prior": prior,
            **{
                k: cv.resize(m.astype("f"), prior.shape[::-1]) > 0.5
                for k, m in zip(MODES, masks, strict=True)
            },
        }


@dataclass
class Inspector:
    review_type = Review
    base: Previous
    review: Review | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        extra = list(extra)
        base = Previous.learn(sources, images, valid, seed, extra=extra)
        layer = base
        while layer is not None and not isinstance(layer, StrokeInspector):
            layer = getattr(layer, "base", getattr(layer, "previous", None))
        if layer is None or layer.filaments is None:
            return cls(base, None)
        return cls(
            base, cls.review_type.learn(layer.filaments.net, images, valid, extra, seed)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
