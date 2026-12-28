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


def residual_kernel(samples, seed):
    """Fit a blind center predictor from randomly sampled healthy neighborhoods."""
    rng = np.random.default_rng(seed)
    xx = np.zeros((25, 25))
    for crop in samples:
        y, x = rng.integers(2, 94, (2, 128))
        patches = np.lib.stride_tricks.sliding_window_view(crop, (5, 5), axis=(0, 1))
        rows = patches[y - 2, x - 2].reshape(-1, 25).astype(float)
        xx += rows.T @ rows
    neighbors = np.arange(25) != 12
    weights = np.linalg.lstsq(
        xx[neighbors][:, neighbors], xx[neighbors, 12], rcond=None
    )[0]
    kernel = np.zeros(25, dtype="f")
    kernel[neighbors] = -weights
    kernel[12] = 1
    return kernel.reshape(5, 5)


def measure(crop, width=17, kernel=None):
    if not 1 <= width <= 17 or width % 2 == 0:
        raise ValueError("Use an odd averaging width between 1 and 17")
    color = cv.resize(crop, (1, 1), interpolation=cv.INTER_AREA)[0, 0].astype("f") / 255
    a = crop.astype("f")
    if kernel is None:
        residual = np.abs(a - cv.GaussianBlur(a, (5, 5), 1)).mean(2)
    else:
        residual = np.abs(cv.filter2D(a, -1, kernel)).mean(2)
    field = cv.blur(residual, (width, width))
    # Floating-point convolution can leave a residual on a flat crop.
    if field.max() <= 4 * np.spacing(np.float32(255)):
        field.fill(0)
    return color, np.array([field[m].max() for m in BANDS]), field


def observations(images, support, width=17):
    return [measure(c, width)[:2] for im in images for _, c in crops(im, support)]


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
    width: int = 17
    kernel: np.ndarray | None = None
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
    def learn(cls, support, train, val, seed, width=17):
        if support is None:
            return None
        return cls.calibrate(
            support,
            observations(train, support, width),
            observations(val, support, width),
            seed,
            width,
        )

    @classmethod
    def calibrate(cls, support, training, validation, seed, width=17, kernel=None):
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
            width,
            kernel,
        )
        errors = y[:, None] - self.predict(x)
        self.limits = errors.max(0)
        self.rmse = np.sqrt(np.mean(errors[n:] ** 2, axis=(0, 2)))
        return self

    def options(self, image, prior):
        r = self.support.scale
        if prior.sum() >= (17 * r / 48) ** 2:
            return [prior] * len(self.names)
        return self.inspect(crops(image, self.support), prior)

    def inspect(self, components, prior):
        r = self.support.scale
        results = [np.zeros_like(prior) for _ in self.names]
        for (x, y), crop in components:
            color, peaks, field = measure(crop, self.width, self.kernel)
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
