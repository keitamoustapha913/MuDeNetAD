"""Learn local appearance changes on automatically located components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_ragged_edge as texture
from .site_crowd import locate


def features(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2YCrCb).astype("f")
    result = [texture.features(im), cv.blur(x, (3, 3))]
    for w in (7, 17, 33):
        m = cv.blur(x, (w, w))
        result.extend([m - x, np.sqrt(np.maximum(0, cv.blur(x * x, (w, w)) - m * m))])
    return np.dstack(result)


def examples(cubes, seed):
    rng = np.random.default_rng(seed)
    out = []
    y, x = np.mgrid[:96, :96]
    # Use the same positions before and after the edit so that the network
    # cannot solve this task by learning where edits tend to be placed.
    for c in cubes:
        cy, cx = rng.uniform(18, 78, 2)
        a = rng.uniform(0, np.pi)
        u = (x - cx) * np.cos(a) + (y - cy) * np.sin(a)
        v = (y - cy) * np.cos(a) - (x - cx) * np.sin(a)
        w = rng.uniform(4, 20)
        h = rng.uniform(2, w)
        noise = cv.resize(
            rng.standard_normal((15, 15)).astype("f"),
            (96, 96),
            interpolation=cv.INTER_CUBIC,
        )
        mask = ((u / w) ** 2 + (v / h) ** 2 + noise * 0.22 < 1).astype("f")
        if not mask.any():
            continue
        alpha = cv.GaussianBlur(mask, (0, 0), rng.uniform(0.4, 2))
        z = c.astype("f")
        delta = (
            rng.uniform(-85, 85)
            + rng.normal(0, 18, 3)
            + noise[:, :, None] * rng.uniform(1, 35)
        )
        altered = np.clip(z + delta * alpha[:, :, None], 0, 255).astype("B")
        ids = rng.choice(np.flatnonzero(mask), 64)
        out.append([features(a).reshape(-1, 36)[ids] for a in (c, altered)])
    if not out:
        return None
    return np.stack(out).transpose(1, 0, 2, 3).reshape(2, -1, 36)


def fit(data, seed, steps=700):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        a = torch.from_numpy(data)
        mean = a.mean((0, 1))
        sd = a.std((0, 1)).clamp_min(0.01)
        a = (a - mean) / sd
        nn = torch.nn
        net = nn.Sequential(
            nn.Linear(a.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            v = net(a[:, torch.randint(a.shape[1], (256,))]).squeeze(-1)
            loss = (
                nn.functional.softplus(v[0]).mean()
                + nn.functional.softplus(-v[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), mean, sd


def crop(image, point, radius):
    patch = cv.getRectSubPix(
        image, (2 * radius, 2 * radius), tuple(map(float, point[:2]))
    )
    return cv.resize(patch, (96, 96), interpolation=cv.INTER_AREA)


def score(field):
    y, x = np.mgrid[-47.5:48, -47.5:48]
    return np.where(x * x + y * y < 35**2, cv.blur(field, (9, 9)), -np.inf)


def project(field, point, radius, shape):
    surface = score(field)
    a, b = np.unravel_index(surface.argmax(), surface.shape)
    mask = field > 1
    if not mask.any():
        return np.zeros(shape, bool)
    _, labels = cv.connectedComponents(mask.astype("B"))
    i, j = np.where(mask)
    idx = np.argmin((i - a) ** 2 + (j - b) ** 2)
    blob = labels == labels[i[idx], j[idx]]
    scale = 2 * radius / 96
    mat = np.array(
        [[scale, 0, point[0] - 47.5 * scale], [0, scale, point[1] - 47.5 * scale]]
    )
    return cv.warpAffine(blob.astype("B"), mat, shape[::-1], flags=cv.INTER_NEAREST) > 0


@dataclass
class Scuff:
    model: tuple
    floor: float
    limit: float

    @classmethod
    def learn(cls, mix, train, validation, seed):
        if not len(train) or not len(validation):
            return None
        crowd = mix.crowd
        bank = [
            crop(im, p, crowd.radius)
            for im, points in zip(train, mix.layouts, strict=True)
            for p in points[:, ::-1]
        ]
        if not bank:
            return None
        data = examples(bank, seed)
        if data is None:
            return None
        model = fit(data, seed)

        def peak(c):
            return float(score(texture.logits(model, features(c))).max())

        points = locate(crowd.detector, validation)[:, :-1]
        held = max(
            peak(crop(im, p, crowd.radius))
            for im, row in zip(validation, points, strict=True)
            for p in row
        )
        limit = max(held, float(np.percentile([peak(c) for c in bank], 99.5)))
        return cls(model, float(points[:, :, 2].min()), limit)

    def predict(self, mix, image, prior):
        if prior.any():
            return prior
        crowd = mix.crowd
        points = np.column_stack(crowd.detector.locate(image))
        result = prior
        for p in points[:-1]:
            if p[2] < self.floor:
                continue
            field = texture.logits(self.model, features(crop(image, p, crowd.radius)))
            if score(field).max() > self.limit:
                result = result | project(field, p, crowd.radius, prior.shape)
        return result
