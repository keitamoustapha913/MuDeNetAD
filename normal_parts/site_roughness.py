"""Estimate normal fine texture across each discovered component."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_interior import crops

# The 17-pixel window fits inside the 96-pixel crop at these radii.
_y, _x = np.mgrid[-47.5:48, -47.5:48]
RING = (np.hypot(_x, _y) // 8).astype(int)
BANDS = tuple(RING == i for i in range(5))


def measure(crop):
    color = cv.resize(crop, (1, 1), interpolation=cv.INTER_AREA)[0, 0].astype("f") / 255
    a = crop.astype("f")
    residual = np.abs(a - cv.GaussianBlur(a, (5, 5), 1)).mean(2)
    field = cv.blur(residual, (17, 17))
    # Floating-point convolution can leave a residual on a flat crop.
    if field.max() <= 4 * np.spacing(np.float32(255)):
        field.fill(0)
    return color, np.array([field[m].max() for m in BANDS]), field


def observations(images, support):
    return [measure(c)[:2] for im in images for _, c in crops(im, support)]


def fit(x, y, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, len(BANDS)))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        a, t = torch.Tensor(x), torch.Tensor(y)
        for _ in range(300):
            loss = (net(a) - t).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def outline(field, band):
    y, x = np.unravel_index(np.where(BANDS[band], field, -1).argmax(), field.shape)
    _, cc = cv.connectedComponents(
        ((field > field[y, x] * 0.5) & (RING < len(BANDS))).astype("B")
    )
    return (cc > 0) & (cc == cc[y, x])


@dataclass
class Roughness:
    support: object
    average: np.ndarray
    linear: np.ndarray
    net: torch.nn.Module
    limits: np.ndarray
    rmse: np.ndarray
    names = ("roughness_mean", "roughness_linear", "roughness_neural")

    @torch.no_grad()
    def predict(self, x):
        return np.stack(
            [
                np.broadcast_to(self.average, (len(x), len(BANDS))),
                np.c_[x, np.ones(len(x))] @ self.linear,
                self.net(torch.Tensor(x)).numpy(),
            ],
            axis=1,
        )

    @classmethod
    def learn(cls, support, train, val, seed):
        if support is None:
            return None
        return cls.calibrate(
            support, observations(train, support), observations(val, support), seed
        )

    @classmethod
    def calibrate(cls, support, training, validation, seed):
        if not training or not validation:
            return None
        x, y = map(np.stack, zip(*(training + validation)))
        n = len(training)
        linear = np.linalg.lstsq(np.c_[x[:n], np.ones(n)], y[:n], rcond=None)[0]
        self = cls(
            support,
            y[:n].mean(0),
            linear,
            fit(x[:n], y[:n], seed),
            np.zeros(0),
            np.zeros(0),
        )
        errors = y[:, None] - self.predict(x)
        self.limits = errors.max(0)
        self.rmse = np.sqrt(np.mean(errors[n:] ** 2, axis=(0, 2)))
        return self

    def options(self, image, prior):
        r = self.support.scale
        if prior.sum() >= (17 * r / 48) ** 2:
            return [prior] * len(self.names)
        results = [np.zeros_like(prior) for _ in self.names]
        for (x, y), crop in crops(image, self.support):
            color, peaks, field = measure(crop)
            excess = peaks - self.predict(color[None])[0] - self.limits
            for result, delta in zip(results, excess, strict=True):
                if delta.max() > 0:
                    patch = outline(field, delta.argmax())
                    result[y - r : y + r, x - r : x + r] |= (
                        cv.resize(
                            patch.astype("B"),
                            (2 * r, 2 * r),
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
        return [m if m.any() else prior for m in results]
