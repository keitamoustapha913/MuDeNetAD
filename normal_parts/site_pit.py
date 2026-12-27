"""Learn to distinguish dark surface changes from healthy component centers."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_crowd import Crowd
from .site_film import views
from .site_manifold import choose


def candidates(im, radius=32):
    light = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    dark = cv.GaussianBlur(light, (9, 9), 1.6)
    d = cv.blur(light, (25, 25)) - dark
    y, x = np.where((dark == cv.erode(dark, np.ones((9, 9), "B"))) & (d > 5))
    ids = np.argsort(-d[y, x])
    return [
        (int(x[i]), int(y[i]))
        for i in ids
        if (x[i] - 47.5) ** 2 + (y[i] - 47.5) ** 2 < radius**2
    ][:6]


def describe(im, xy):
    p = cv.getRectSubPix(im, (49, 49), xy).astype("f")
    return np.concatenate(
        [
            np.concatenate([v.mean(0), v.std(0), v.min(0), v.max(0)])
            for v in [p[m] for m in RINGS]
        ]
    )


yy, xx = np.mgrid[-24:25, -24:25]
rad = np.hypot(xx, yy)
RINGS = [
    (rad >= a) & (rad < b)
    for a, b in zip([0, 2, 4, 6, 9, 13, 18], [2, 4, 6, 9, 13, 18, 24])
]


def alter(im, rng, focused):
    pts = candidates(im) if focused else []
    if pts and rng.random() < 0.65:
        x, y = pts[0]
    else:
        x, y = rng.integers(25, 71, 2)
    x, y = np.clip([x, y], 24, 71)
    a = rng.uniform(4, 13 if focused else 16)
    b = a * rng.uniform(0.5, 1.3)
    v = np.hypot(xx / a, yy / b)
    alpha = np.clip((1 - v) * rng.uniform(1, 6), 0, 1) * rng.uniform(0.35, 0.95)
    out = im.copy()
    p = out[y - 24 : y + 25, x - 24 : x + 25]
    p[:] = np.clip(
        p * (1 - alpha[..., None])
        + rng.uniform(0, 55 if focused else 40, 3) * alpha[..., None],
        0,
        255,
    )
    return [
        describe(out, pt)
        for pt in candidates(out)
        if np.hypot(pt[0] - x, pt[1] - y) < a * 0.75
    ]


def features(cubes):
    return [
        [(pt, describe(im, pt)) for pt in candidates(im)]
        for im in cubes.reshape(-1, 96, 96, 3)
    ]


def fit(good, bad, seed, focused):
    torch.manual_seed(seed)
    mean = good.mean(0)
    std = good.std(0) + 1
    x = torch.from_numpy((np.vstack([good, bad]) - mean) / std)
    y = torch.arange(len(x)) >= len(good)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1200 if focused else 600):
        k = torch.randint(len(x), (128,))
        score = net(x[k] + torch.randn_like(x[k]) * (0.12 if focused else 0.06))
        loss = nn.functional.binary_cross_entropy_with_logits(score[:, 0], y[k].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mean, std


@torch.no_grad()
def score(models, batch):
    return np.mean(
        [net(torch.from_numpy((batch - m) / s))[:, 0].tolist() for net, m, s in models],
        axis=0,
    )


def outline(crop, xy, p, radius, shape):
    x, y = xy
    g = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
    patch = cv.getRectSubPix(g, (49, 49), xy)
    # Estimate the undamaged brightness from the outer neighborhood.
    base = np.median(patch[(rad >= 14) & (rad < 20)])
    threshold = base * 0.8 + patch[24, 24] * 0.2
    active = (patch < threshold) & (rad < 14)
    if not active[24, 24]:
        return np.zeros(shape, bool)
    labels = cv.connectedComponents(active.astype("uint8"))[1]
    scale = radius / 48
    u, v = p[:2] + (np.array([x, y]) - 47.5 - 24) * scale
    mat = np.float32([[scale, 0, u], [0, scale, v]])
    return cv.warpAffine(np.float32(labels == labels[24, 24]), mat, shape[::-1]) > 0.5


@dataclass
class Pits:
    model: Crowd
    floor: float
    groups: list
    segment: Callable = outline

    @classmethod
    def learn(cls, train, val, seed):
        model = landmarks(train, val)
        return None if model is None else cls.train_on(model, train, val, seed)

    @classmethod
    def train_on(cls, model, train, val, seed):
        _, a = views(model, train)
        pts, b = views(model, val)
        good = np.array([v for row in features(a) for _, v in row])
        valid = np.array([v for row in features(b) for _, v in row])
        if not len(good) or not len(valid):
            return None
        groups = []
        for focused in (False, True):
            rng = np.random.default_rng(seed)
            bad = np.array(
                [
                    v
                    for im in a.reshape(-1, 96, 96, 3)
                    for _ in range(4)
                    for v in alter(im, rng, focused)
                ]
            )
            if not len(bad):
                return None
            with torch.random.fork_rng(devices=[]):
                models = [fit(good, bad, seed + i, focused) for i in range(4)]
            groups.append((models, score(models, np.vstack([good, valid])).max()))
        return cls(model, pts[:, :-1, 2].min(), groups)

    def options(self, im):
        pts, cubes = views(self.model, [im])
        result = {
            k: np.zeros(im.shape[:2], bool)
            for k in ("random", "focused", "both", "unguarded")
        }
        for point, crop, row in zip(
            pts[0, :-1], cubes[0], features(cubes), strict=True
        ):
            if not row:
                continue
            batch = np.stack([v for _, v in row])
            decisions = [score(models, batch) > limit for models, limit in self.groups]
            for (xy, _), a, b in zip(row, *decisions, strict=True):
                if not (a or b):
                    continue
                mask = self.segment(crop, xy, point, self.model.radius, im.shape[:2])
                if a and b:
                    result["unguarded"] |= mask
                if point[2] >= self.floor:
                    if a:
                        result["random"] |= mask
                    if b:
                        result["focused"] |= mask
                    if a and b:
                        result["both"] |= mask
        return result

    def refine(self, im, prior):
        return prior if prior.any() else self.options(im)["both"]


def landmarks(train, val):
    models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
    best, _ = choose(models, val)
    return models.get(best)


def separated(crop):
    """Compare local contrast relative to the brightness at each minimum."""
    g = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f"), (9, 9), 1.6)
    d = (cv.blur(g, (25, 25)) - g) / (g + 1)
    pts = sorted(candidates(crop, 42), key=lambda p: -d[p[1], p[0]])
    return [
        (float(d[y, x]), (x, y))
        for i, (x, y) in enumerate(pts)
        if all(np.hypot(x - u, y - v) > 16 for u, v in pts[:i])
    ]


@dataclass
class SpotReview:
    inspector: Pits
    limit: float
    pairing: Callable = separated

    @staticmethod
    def calibrate(model, train, val, pairing=separated):
        limit = 0.0
        for images in (train, val):
            points, cubes = views(model, images)
            for p, crop in zip(
                points[:, :-1].reshape(-1, 3), cubes.reshape(-1, 96, 96, 3), strict=True
            ):
                if p[2] <= model.limit:
                    continue
                peaks = pairing(crop)
                if len(peaks) > 1:
                    limit = max(limit, peaks[1][0])
        return limit if limit else np.inf

    @classmethod
    def learn(cls, train, val, seed):
        inspector = Pits.learn(train, val, seed)
        if inspector is None:
            return None
        return cls(inspector, cls.calibrate(inspector.model, train, val))

    def options(self, im):
        rows = self.inspector.options(im)
        rows["pair"] = np.zeros(im.shape[:2], bool)
        rows["review"] = rows["both"].copy()
        model = self.inspector.model
        points, cubes = views(model, [im])
        for p, crop in zip(points[0, :-1], cubes[0], strict=True):
            if p[2] <= model.limit:
                continue
            peaks = self.pairing(crop)
            if len(peaks) < 2 or peaks[1][0] <= self.limit:
                continue
            pair = np.zeros_like(rows["pair"])
            for _, xy in peaks[:2]:
                pair |= self.inspector.segment(crop, xy, p, model.radius, im.shape[:2])
            rows["pair"] |= pair
            if (pair & rows["unguarded"]).any():
                rows["review"] |= pair
        return rows

    def refine(self, im, prior):
        return prior if prior.any() else self.options(im)["review"]
