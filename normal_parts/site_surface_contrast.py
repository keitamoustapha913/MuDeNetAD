"""Identify unexpected contrast on a learned exposed surface between moving parts."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def patches(im, region, cut, scale):
    y, x = np.where(region)
    y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1
    sub = im[y0:y1, x0:x1].astype("f")
    keep = ((sub.min(2) > cut) & region[y0:y1, x0:x1]).astype("f")
    z = np.dstack([sub.mean(2), np.diff(sub, axis=2)])
    out = []
    for divisor in (16, 8, 4):
        r = 2 * (scale // divisor) + 1
        den = cv.blur(keep, (r, r))
        p, q = np.where(den[::4, ::4] > 0.92)
        p *= 4
        q *= 4
        a = cv.blur(z * keep[:, :, None], (r, r))[p, q] / den[p, q, None]
        b = cv.blur(z**2 * keep[:, :, None], (r, r))[p, q] / den[p, q, None]
        sd = np.sqrt(np.maximum(b - a**2, 0))
        out.append(
            np.column_stack([p + y0, q + x0, np.full(len(p), r), a, sd]).astype("f")
        )
    rows = np.vstack(out)
    distance = cv.distanceTransform(
        ((im.min(2) > cut) & region).astype("B"), cv.DIST_L2, 5
    )
    return np.column_stack([rows, distance[tuple(rows[:, :2].astype(int).T)]])


def fit_color(t, seed, steps=1100):
    """Predict the color differences and their uncertainty given local contrast."""
    nn = torch.nn

    def features(a):
        return torch.from_numpy(a[:, [0, 1, 2, 3, 6]].copy())

    a = features(t)
    y = torch.from_numpy(t[:, 4:6].copy())
    mu = a.mean(0)
    sd = a.std(0).clip(min=1)
    my = y.mean(0)
    sy = y.std(0).clip(min=1)
    a = (a - mu) / sd
    y = (y - my) / sy
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = nn.Sequential(
            nn.Linear(5, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 4)
        )
        opt = torch.optim.AdamW(m.parameters(), lr=0.004)
        for _ in range(steps):
            j = torch.randint(len(a), (512,))
            center, log = m(a[j]).chunk(2, dim=1)
            log = log.clamp(-6, 6)
            loss = ((center - y[j]).square() * torch.exp(-log) + log).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def pred(x):
        c, log = m((features(x) - mu) / sd).chunk(2, dim=1)
        return (
            ((torch.from_numpy(x[:, 4:6]) - my) / sy - c)
            * torch.exp(-0.5 * log.clamp(-6, 6))
        ).numpy()

    return pred


def fit_contrast(t, seed, steps=1100):
    """Estimate the 99th percentile of ordinary brightness variation."""
    nn = torch.nn

    def features(a):
        return torch.from_numpy(a[:, [0, 1, 2, 3, 4, 5, 9]].copy())

    a = features(t)
    y = torch.from_numpy(t[:, 6:7].copy())
    mu = a.mean(0)
    sd = a.std(0).clip(min=1)
    a = (a - mu) / sd
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = nn.Sequential(
            nn.Linear(7, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        opt = torch.optim.AdamW(m.parameters(), lr=0.004)
        for _ in range(steps):
            j = torch.randint(len(a), (512,))
            error = y[j] - m(a[j])
            loss = torch.maximum(0.99 * error, -0.01 * error).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def pred(x):
        c = m((features(x) - mu) / sd)
        return c.numpy().ravel()

    return pred


def scores(rows, models, scale):
    votes = []
    for color, contrast in models:
        excess = np.maximum(0, rows[:, 6] - contrast(rows))
        fade = np.maximum(0, -color(rows).sum(1))
        interior = np.where(rows[:, 9] > scale / 4, excess, 0)
        local = np.where(rows[:, 9] > scale / 8, excess * fade, 0)
        votes.append(np.column_stack([interior, local]))
    return np.minimum.reduce(votes)


def local_outline(im, point, scale):
    """Seed a graph cut at a compact contrast and color warning."""
    y, x = point
    r = scale
    crop = cv.copyMakeBorder(im, r, r, r, r, cv.BORDER_REFLECT)[
        y : y + 2 * r, x : x + 2 * r
    ]
    d = np.hypot(*np.ogrid[-r:r, -r:r])
    mask = np.where(
        d < r / 8,
        cv.GC_FGD,
        np.where(
            d < r / 4, cv.GC_PR_FGD, np.where(d < 3 * r / 4, cv.GC_PR_BGD, cv.GC_BGD)
        ),
    ).astype("B")

    def segment():
        # Keep OpenCV's thread-local random state separate from later inspections.
        cv.setRNGSeed(42)
        cv.grabCut(crop, mask, None, None, None, 4, cv.GC_INIT_WITH_MASK)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(segment).result()
    out = np.zeros((im.shape[0] + 2 * r, im.shape[1] + 2 * r), bool)
    out[y : y + 2 * r, x : x + 2 * r] = (mask % 2) > 0
    return out[r:-r, r:-r]


@dataclass
class Surface:
    region: np.ndarray
    cut: float
    scale: int
    occupied: np.ndarray
    models: list
    limits: np.ndarray
    names = ("surface_interior", "surface_local", "surface_combined")

    @classmethod
    def learn(cls, glint, train, val, seeds=(42, 7)):
        if (
            glint is None
            or glint.scale < 16
            or not glint.region.any()
            or not len(train)
            or not len(val)
        ):
            return None
        region, cut, scale = glint.region, glint.cut, glint.scale
        total = np.zeros(region.shape, np.int32)
        bank = []
        for im in train:
            total += im.min(2) <= cut
            bank.append(patches(im, region, cut, scale))
        t = np.vstack(bank)
        del bank
        v = np.vstack([patches(im, region, cut, scale) for im in val])
        if len(t) < 2 or not len(v):
            return None
        models = [(fit_color(t, s), fit_contrast(t, s)) for s in seeds]
        limits = np.maximum(
            scores(t, models, scale).max(0), scores(v, models, scale).max(0)
        )
        return cls(
            region, cut, scale, region & (2 * total > len(train)), models, limits
        )

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        rows = patches(im, self.region, self.cut, self.scale)
        if not len(rows):
            return [prior] * len(self.names)
        response = scores(rows, self.models, self.scale)
        interior, local = response.max(0) > self.limits
        exposed = self.occupied & (im.min(2) > self.cut) if interior else prior
        point = rows[response[:, 1].argmax(), :2].astype(int)
        spot = local_outline(im, point, self.scale) if local else prior
        return [exposed, spot, exposed | spot]
