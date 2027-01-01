"""Learn interruptions in narrow links between recurring components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_conduit as tube
from . import shared_pairing as previous


@dataclass
class Path:
    width: np.ndarray
    center: np.ndarray
    origin: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    along: np.ndarray


def extract(im, model):
    obs = tube.observe(im, model.pair)
    if obs is None:
        return None
    _, _, p = obs
    d = np.linalg.norm(p[1] - p[0])
    u = (p[1] - p[0]) / d
    v = np.array([-u[1], u[0]])
    a = np.arange(-round(d * 0.32), round(d * 0.32) + 1)
    b = np.arange(-round(d * 0.4), round(d * 0.4) + 1)
    m = p.mean(0) + a[:, None] * u + b[:, None, None] * v
    pixels = cv.remap(im, m.astype("f"), None, cv.INTER_LINEAR).astype("f")
    centered = pixels - pixels.mean(2, keepdims=True)
    power = np.linalg.norm(centered, axis=2)
    peaks = centered[power.argmax(0), np.arange(len(a))]
    color = np.median(peaks[power.max(0) >= np.median(power.max(0))], 0)
    if color @ color < 100:
        return
    score = centered @ color / (color @ color)
    fg = score > 0.45
    n = fg.sum(0)

    keep = n > 0
    if not keep.any():
        return None
    # A stray colored pixel far from the path can move the mean by a whole width.
    area = fg.cumsum(0)
    center = (b[(area >= (n + 1) // 2).argmax(0)] + b[(area > n // 2).argmax(0)]) * 0.5
    line = np.interp(a, a[keep], center[keep])
    return Path(n, line, p.mean(0), u, v, a)


def features(r, d):
    n, line = r.width, r.center
    gap = max(1, round(d / 4))
    x = np.arange(len(n))
    bend = abs(np.interp(x + gap, x, line) - np.interp(x - gap, x, line))
    return np.stack([n / d - 1, bend.clip(0, d) / d]).astype("f")


@torch.random.fork_rng(devices=[])
def train(records, d, seed, width_only=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(
        torch.nn.Conv1d(2, 16, 5, padding=2),
        torch.nn.SiLU(),
        torch.nn.Conv1d(16, 16, 5, padding=2),
        torch.nn.SiLU(),
        torch.nn.Conv1d(16, 1, 1),
    )
    x = np.stack(
        [
            features(r, d)[:, len(r.width) // 2 - 48 : len(r.width) // 2 + 48]
            for r in records
            if r and len(r.width) >= 96
        ]
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.009)
    for _ in range(220):
        batch = x[rng.integers(len(x), size=32)].copy()
        length = rng.integers(1, 65, (32, 1))
        start = rng.integers(0, 97 - length)
        mask = (np.arange(96) >= start) & (np.arange(96) < start + length)
        depth = rng.uniform(0.25, 1, (32, 1)) * rng.choice([-1, 1], (32, 1))
        batch[:, 0] += mask * depth
        batch[:, 1] += mask * rng.uniform(0, 0.35, (32, 96))
        if width_only:
            batch[:, 1] = 0
        opt.zero_grad()
        out = net(torch.from_numpy(batch))[:, 0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            out, torch.from_numpy(mask.astype("f"))
        )
        loss.backward()
        opt.step()
    return net.eval()


def render(shape, r, z, lim, d):
    n, line, p, u, v, a = r.width, r.center, r.origin, r.axis, r.normal, r.along
    out = np.zeros(shape, "B")
    active = np.flatnonzero(z > 0)
    for ids in np.split(active, np.flatnonzero(np.diff(active) > 1) + 1):
        if not len(ids):
            continue
        start, stop = ids[0], ids[-1]
        if start < d // 2 or stop >= len(n) - d // 2 or z[ids].max() <= lim:
            continue
        before = np.median(line[max(0, start - 5) : start])
        after = np.median(line[stop + 1 : stop + 6])
        pad = max(1, round((d - len(ids)) / 2))
        x0, x1 = a[start] - pad, a[stop] + pad
        h = (d - 1) / 2
        if len(ids) < d * 2 or n[ids].mean() > d:
            l0 = l1 = min(before, after) - h
            r0 = r1 = max(before, after) + h
        else:
            l0, l1 = before - h, after - h
            r0, r1 = before + h, after + h
        points = p + np.array([[x0, l0], [x1, l1], [x1, r1], [x0, r0]]) @ np.stack(
            [u, v]
        )
        cv.fillConvexPoly(out, np.rint(points).astype("i"), 1)
    return out > 0


@dataclass
class Breaks:
    conduit: tube.Conduit
    diameter: int
    net: torch.nn.Module
    width_net: torch.nn.Module
    limits: dict
    samples: int

    @classmethod
    def learn(cls, conduit, images, valid, seed):
        if conduit is None or not len(images) or not len(valid):
            return None
        records = [extract(im, conduit) for im in [*images, *valid]]
        if any(r is None or len(r.width) < 96 for r in records):
            return None
        fit = records[: len(images)]
        d = round(float(np.median(np.concatenate([r.width for r in fit]))))
        if not 2 <= d <= 32:
            return None
        model = cls(
            conduit, d, train(fit, d, seed), train(fit, d, seed, True), {}, len(fit)
        )
        for r in records:
            for key, z in model.scores(r).items():
                model.limits[key] = max(
                    model.limits.get(key, 0), float(z[d // 2 : -(d // 2)].max())
                )
        return model

    @torch.no_grad()
    def scores(self, r):
        x = features(r, self.diameter)
        full = self.net(torch.tensor(x[None]))[0, 0].numpy()
        x[1] = 0
        width = self.width_net(torch.tensor(x[None]))[0, 0].numpy()
        return {"direct": np.abs(x[0]) - 0.25, "width": width, "complete": full}

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "direct", "width", "complete"), prior)
        if prior.any():
            return result
        r = extract(image, self.conduit)
        if r is not None:
            for key, z in self.scores(r).items():
                result[key] = render(prior.shape, r, z, self.limits[key], self.diameter)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    breaks: Breaks | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        current = base
        while current is not None and not isinstance(current, tube.Inspector):
            current = getattr(current, "base", None)
        return cls(
            base,
            Breaks.learn(current.conduit if current else None, images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.breaks is None
            else self.breaks.options(image, prior)["complete"]
        )
