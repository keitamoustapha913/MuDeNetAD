"""Learn smooth foreign strips from simulated insertions in a moving inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_filament import length, segments
from .site_thread import fit


def pairs(im, box):
    a = segments(im)
    l = length(a)
    u = (a[:, 2:] - a[:, :2]) / l[:, None]
    v = np.stack([-u[:, 1], u[:, 0]], 1)
    c = (a[:, 2:] + a[:, :2]) / 2
    d = c[None, :, :] - c[:, None, :]
    w = (d * v[:, None, :]).sum(2)
    h = (d * u[:, None, :]).sum(2)
    overlap = np.minimum(
        np.minimum(l[:, None], l[None, :]), (l[:, None] + l[None, :]) / 2 - abs(h)
    )
    x, y, b, t = box
    inside = (c[:, 0] > x) & (c[:, 0] < x + b) & (c[:, 1] > y) & (c[:, 1] < y + t)
    i, j = np.where(
        (u @ u.T < -0.996)
        & (w < -2)
        & (w > -28)
        & (l[:, None] >= l[None, :])
        & (overlap > 24)
        & inside[:, None]
        & inside[None, :]
    )
    if not len(i):
        return np.empty((0, 6)), np.empty((0, 5))
    mid = (
        c[i]
        + np.clip(h[i, j], -l[i] / 2 + overlap[i, j] / 2, l[i] / 2 - overlap[i, j] / 2)[
            :, None
        ]
        * u[i]
        + w[i, j, None] * v[i] / 2
    )
    step = overlap[i, j, None] * u[i]
    grid = (
        mid[:, None, None]
        + np.linspace(-0.43, 0.43, 96)[None, :, None, None] * step[:, None, None]
        + np.linspace(-0.35, 0.35, 7)[None, None, :, None]
        * (w[i, j, None] * v[i])[:, None, None]
    )
    z = (
        cv.remap(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY),
            grid.reshape(-1, 7, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
        )
        .reshape(len(i), 96, 7)
        .astype("f")
    )
    jitter = np.abs(np.diff(z, axis=1)).mean(1)
    features = np.column_stack(
        (
            overlap[i, j],
            -w[i, j],
            z.mean((1, 2)),
            z.std(1).mean(1),
            jitter.mean(1),
            jitter.min(1),
        )
    )
    center = c[i] + w[i, j, None] * v[i] / 2
    return features, np.column_stack(
        (center - l[i, None] * u[i] / 2, center + l[i, None] * u[i] / 2, -w[i, j])
    )


def synth(im, box, rng):
    x, y, w, h = box
    theta = rng.uniform(0, np.pi)
    delta = rng.uniform(30, min(w, h) * 0.42) * np.array([np.cos(theta), np.sin(theta)])
    center = rng.uniform([x, y] + abs(delta), [x + w, y + h] - abs(delta))
    ends = np.rint([center - delta, center + delta]).astype(int)
    width = int(rng.integers(3, 14))
    color = int(rng.integers(110, 250))
    sample = im.copy()
    cv.line(sample, *ends, (color,) * 3, width, cv.LINE_AA)
    cv.line(sample, *ends, (min(255, color + 45),) * 3, max(1, width // 3), cv.LINE_AA)
    alpha = rng.uniform(0.55, 0.95)
    f, p = pairs(cv.addWeighted(sample, alpha, im, 1 - alpha, 0), box)
    rel = p[:, :4].reshape(-1, 2, 2) - center
    normal = np.array([-np.sin(theta), np.cos(theta)])
    return f[
        (abs(rel @ normal).max(1) < width / 2 + 2)
        & (
            abs(rel @ np.array([np.cos(theta), np.sin(theta)])).max(1)
            < np.linalg.norm(delta) + 6
        )
    ]


def outline(im, row, extend):
    a, b, w = row[:2], row[2:4], row[4]
    axis = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-axis[1], axis[0]])
    length = round(np.linalg.norm(b - a))
    pad = round(7 * w)
    r = round(3 * w)
    grid = (
        a
        + np.arange(-pad, length + pad + 1)[:, None, None] * axis
        + np.arange(-r, r + 1)[None, :, None] * normal
    )
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    view = cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR).astype("f")
    profile = np.median(view[pad:-pad], axis=0)
    width = w
    if extend:
        sides = []
        for z in (profile[r::-1], profile[r:]):
            bg = np.median(z[round(2 * w) :])
            edges = np.flatnonzero(z < bg + 6)
            sides.append(edges[0] if len(edges) else round(w))
        width = np.clip(sum(sides) * 0.55, 0.8 * w, 2 * w)
        shift = (sides[1] - sides[0]) * normal / 2
        a, b = a + shift, b + shift
        middle = view[:, r - round(w / 2) : r + round(w / 2) + 1].mean(1)
        high = middle > np.median(middle[pad:-pad]) * 0.7
        for sign in (-1, 1):
            values = high[:pad][::-1] if sign < 0 else high[-pad:]
            stop = np.flatnonzero(~values)
            shift = stop[0] if len(stop) else 0
            if sign < 0:
                a = a - axis * shift
            else:
                b = b + axis * shift
    else:
        width = w / 2
    box = np.rint(
        [a - normal * width, a + normal * width, b + normal * width, b - normal * width]
    ).astype("i")
    return cv.fillConvexPoly(np.zeros(gray.shape, "B"), box, 1) > 0


@dataclass
class Strip:
    names = ("strip_core", "strip_extent")
    box: tuple
    radius: int
    model: object
    limit: float
    replace_limit: float

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        radius = 2 * area.inv.pop.radius
        x, y, w, h = cv.boundingRect(area.inv.region.astype("B"))
        box = x + radius, y + radius, w - 2 * radius, h - 2 * radius
        if min(box[2:]) < 80:
            return None
        rng = np.random.default_rng(seed)
        good = np.concatenate([pairs(im, box)[0] for im in train[::3]])
        fake = np.concatenate([synth(im, box, rng) for im in train[::2]])
        valid = np.concatenate([pairs(im, box)[0] for im in val])
        return cls.fit(box, radius, good, fake, valid, seed)

    @classmethod
    def fit(cls, box, radius, good, fake, valid, seed):
        valid = valid[valid[:, 0] > 2.5 * radius]
        if min(len(good), len(fake), len(valid)) == 0:
            return None
        model = fit([(good, fake)], seed)
        limit = max(0.0, model(valid).max(), model(good).max())
        return cls(
            box, radius, model, limit, max(limit, np.percentile(model(fake), 25))
        )

    def review(self, im, prior, f, p):
        selected = f[:, 0] > 2.5 * self.radius
        if selected.any():
            scores = self.model(f[selected])
            if scores.max() > (self.replace_limit if prior.any() else self.limit):
                row = p[selected][scores.argmax()]
                return [outline(im, row, flag) for flag in (False, True)]
        return [prior, prior]

    def options(self, im, prior):
        if prior.sum() > self.radius * max(self.box[2:]):
            return [prior, prior]
        return self.review(im, prior, *pairs(im, self.box))
