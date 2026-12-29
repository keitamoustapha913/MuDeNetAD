"""Resolve paired warnings using the color distribution at each brightness."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

WIDTHS = (8, 16, 24, 32, 40, 48, 64, 96, 128)


def features(image):
    b, g, r = cv.split(image.astype("f"))
    return np.stack([(b + g + r) / 3, b - r, g - (b + r) / 2], -1)


def fit(x, seed, steps=500):
    """Fit a conditional Gaussian with a triangular covariance factor."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 5)
        )
        data = torch.tensor(x)
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            z = data[torch.randint(len(data), (1024,))]
            p = net(z[:, :1] / 64 - 2)
            a, b, c, d, e = p.unbind(1)
            u = (z[:, 1] - a) / (1 + c.abs())
            v = (z[:, 2] - b - e * u) / (1 + d.abs())
            loss = (
                0.5 * (u.square() + v.square())
                + torch.log1p(c.abs())
                + torch.log1p(d.abs())
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            a, b, c, d, e = net(torch.arange(256.0)[:, None] / 64 - 2).numpy().T
        return np.stack([a, b, 1 + abs(c), 1 + abs(d), e], axis=-1)


def distance(x, stats):
    a, b, c, d, e = np.moveaxis(stats[x[..., 0].astype(int)], -1, 0)
    u = (x[..., 1] - a) / c
    v = (x[..., 2] - b - e * u) / d
    return u * u + v * v


@dataclass
class ColorChoice:
    stats: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, train, validation, seed):
        samples = np.concatenate(
            [features(im[::9, ::9]).reshape(-1, 3) for im in train]
        )
        stats = fit(samples, seed)
        peaks = []
        for im in validation:
            d = distance(features(im), stats)
            peaks.append([cv.blur(d, (w, w)).max() for w in WIDTHS])
        return cls(stats, np.percentile(peaks, 90, axis=0))

    def predict(self, image, prior):
        if not prior.any():
            return prior
        count, labels = cv.connectedComponents(prior.astype("B"))
        if count != 3:
            return prior
        areas = np.bincount(labels.ravel())[1:]
        if areas.min() < WIDTHS[0] ** 2 or areas.max() > WIDTHS[-1] ** 2:
            return prior
        scores = distance(features(image), self.stats)
        means = np.bincount(labels.ravel(), weights=scores.ravel())[1:] / areas
        # A normal two-dimensional standardized residual has expected energy two.
        if means.min() > 2:
            return prior
        unusual = means > np.interp(np.sqrt(areas), WIDTHS, self.limits)
        if unusual.sum() != 1:
            return prior
        return labels == 1 + int(unusual.argmax())
