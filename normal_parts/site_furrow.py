"""Predict the normal contrast of a narrow trough from its two flanks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_interior import crops


def rotation(angle):
    return cv.getRotationMatrix2D((47.5, 47.5), float(angle), 1)


def strongest(crop):
    """Return contrast, orientation and center in rotated coordinates."""
    light = cv.GaussianBlur(crop.max(2).astype("f"), (5, 5), 0.9)
    rows = []
    for angle in range(0, 180, 10):
        g = cv.warpAffine(
            light, rotation(angle), (96, 96), borderMode=cv.BORDER_REFLECT
        )
        d = np.maximum.reduce(
            [
                np.minimum(g[12 + r : 84 + r, 12:84], g[12 - r : 84 - r, 12:84])
                - g[12:84, 12:84]
                for r in (2, 3, 4)
            ]
        )
        q = cv.blur(np.maximum(d, 0), (15, 3))[12:-12, 20:-20]
        y, x = np.unravel_index(q.argmax(), q.shape)
        rows.append((float(q[y, x]), angle, int(x + 32), int(y + 24)))
    return max(rows, key=lambda row: row[0])


def context(crop, line):
    _, angle, x, y = line
    mat = rotation(angle)
    mat[:, 2] += np.array([16 - x, 16 - y])
    a = cv.warpAffine(crop, mat, (33, 33), borderMode=cv.BORDER_REFLECT).astype("f")
    g = a.max(2)
    ring = a[np.r_[0:12, 21:33]]
    sides = np.stack([a[9:13, 9:24].mean((0, 1)), a[20:24, 9:24].mean((0, 1))])
    return np.r_[
        ring.mean((0, 1)),
        ring.std((0, 1)),
        sides.mean(0),
        abs(sides[0] - sides[1]),
        g[:10].std() + g[-10:].std(),
        g[:, :6].mean() + g[:, -6:].mean(),
    ]


def outline(crop, line):
    """Include bright and dark edges attached to the strongest local change."""
    _, angle, x, y = line
    point = cv.invertAffineTransform(rotation(angle)) @ np.array([x, y, 1])
    a = crop.astype("f")
    energy = np.linalg.norm(a - cv.blur(a, (11, 11)), axis=2)
    field = cv.blur(energy, (5, 5))
    radius = np.hypot(*np.mgrid[:96, :96] - point[::-1, None, None])
    field[radius > 32] = 0
    _, peak, _, (x, y) = cv.minMaxLoc(np.where(radius <= 9, field, 0))
    if peak <= 0:
        return np.zeros(field.shape, bool)
    _, labels = cv.connectedComponents((field > peak * 0.35).astype("uint8"))
    return labels == labels[y, x]


@torch.random.fork_rng(devices=[])
def fit(x, y, seed):
    nn = torch.nn
    a = torch.Tensor(x)
    t = torch.Tensor(y)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(a.shape[1], 24),
        nn.SiLU(),
        nn.Linear(24, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        loss = (net(a)[:, 0] - t).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def observe(images, support):
    rows = []
    for image in images:
        for _, crop in crops(image, support):
            line = strongest(crop)
            rows.append((context(crop, line), line[0]))
    return rows


@dataclass
class Furrow:
    support: object
    mean: np.ndarray
    spread: np.ndarray
    linear: np.ndarray
    net: torch.nn.Module
    limits: np.ndarray
    validation_rmse: np.ndarray
    names = ("furrow_constant", "furrow_linear", "furrow_neural")

    @torch.no_grad()
    def errors(self, rows):
        x = (np.stack([v for v, _ in rows]) - self.mean[:-1]) / self.spread[:-1]
        y = np.array([v for _, v in rows]) - self.mean[-1]
        estimates = np.column_stack(
            [np.zeros(len(x)), x @ self.linear, self.net(torch.Tensor(x))[:, 0].numpy()]
        )
        return y[:, None] - self.spread[-1] * estimates

    @classmethod
    def learn(cls, support, train, val, seed):
        if support is None:
            return None
        a = observe(train, support)
        b = observe(val, support)
        if not a or not b:
            return None
        data = np.stack([np.r_[v, y] for v, y in a]).astype(float)
        mean = data.mean(0)
        spread = data.std(0).clip(min=1)
        norm = (data - mean) / spread
        x, y = norm[:, :-1], norm[:, -1]
        model = cls(
            support,
            mean,
            spread,
            np.linalg.lstsq(x, y, rcond=None)[0],
            fit(x, y, seed),
            np.zeros(3),
            np.zeros(3),
        )
        errors = model.errors(a + b)
        model.limits = errors.max(0)
        model.validation_rmse = np.sqrt(np.mean(errors[len(a) :] ** 2, axis=0))
        return model

    def options(self, image, prior):
        if prior.any():
            return [prior] * len(self.names)
        masks = [np.zeros_like(prior) for _ in self.names]
        r = self.support.scale
        for (x, y), crop in crops(image, self.support):
            line = strongest(crop)
            marks = self.errors([(context(crop, line), line[0])])[0] > self.limits
            if marks.any():
                patch = cv.resize(outline(crop, line).astype("f"), (2 * r, 2 * r)) > 0.5
                for m, flag in zip(masks, marks, strict=True):
                    if flag:
                        m[y - r : y + r, x - r : x + r] |= patch
        return masks
