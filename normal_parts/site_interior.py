"""Inspect dark details inside movable components on a learned surface."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_pit as pit


def centers(image, support, fill=True):
    """Estimate inscribed centers without treating bright interior marks as borders."""
    r = support.scale
    low = cv.min(cv.min(image[:, :, 0], image[:, :, 1]), image[:, :, 2])
    mask = cv.medianBlur((low < support.cut).astype("uint8"), 7)
    if fill:
        contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        cv.drawContours(mask, contours, -1, 1, -1)
    distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
    reach = cv.distanceTransform((~support.region).astype("uint8"), cv.DIST_L2, 5)
    distance[reach >= r] = 0
    distance[:r] = distance[-r:] = distance[:, :r] = distance[:, -r:] = 0
    points = []
    while True:
        _, depth, _, xy = cv.minMaxLoc(distance)
        if depth < 0.88 * r:
            return points
        points.append(xy)
        cv.circle(distance, xy, int(1.45 * r), 0, -1)


def crops(image, support):
    r = support.scale
    for x, y in centers(image, support):
        crop = cv.resize(
            image[y - r : y + r, x - r : x + r], (96, 96), interpolation=cv.INTER_AREA
        )
        yield np.array([x, y]), crop


def measure(crop):
    # Keep the entire radius-24 neighborhood inside the normalized component.
    peaks = [
        (value, xy)
        for value, xy in pit.separated(crop)
        if np.linalg.norm(np.array(xy) - 47.5) < 24
    ]
    if not peaks:
        return None
    contrast, xy = peaks[0]
    middle = crop[24:72, 24:72]
    x = np.r_[
        contrast,
        np.linalg.norm(np.array(xy) - 47.5) / 24,
        middle.mean((0, 1)) / 255,
        middle.std((0, 1)) / 255,
    ]
    return x, peaks[1][0] if len(peaks) > 1 else 0, peaks[:2]


def observations(images, support):
    return [
        row
        for im in images
        for _, crop in crops(im, support)
        if (row := measure(crop)) is not None
    ]


def fit(x, y, seed):
    nn = torch.nn
    a = torch.Tensor(x)
    t = torch.Tensor(y)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(a.shape[1], 16),
            nn.SiLU(),
            nn.Linear(16, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(300):
            loss = (net(a)[:, 0] - t).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Interior:
    support: object
    average: float
    linear: np.ndarray
    net: torch.nn.Module
    limits: np.ndarray
    validation_rmse: np.ndarray
    names = ("interior_constant", "interior_linear", "interior_neural")

    @torch.no_grad()
    def predict(self, x):
        return np.column_stack(
            [
                np.full(len(x), self.average),
                np.c_[x, np.ones(len(x))] @ self.linear,
                self.net(torch.Tensor(x))[:, 0].numpy(),
            ]
        )

    @classmethod
    def learn(cls, support, train, val, seed):
        if support is None:
            return None
        real = observations(train, support)
        valid = observations(val, support)
        if not real or not valid:
            return None
        x = np.stack([r[0] for r in real + valid])
        y = np.array([r[1] for r in real + valid], dtype=float)
        n = len(real)
        linear = np.linalg.lstsq(np.c_[x[:n], np.ones(n)], y[:n], rcond=None)[0]
        net = fit(x[:n], y[:n], seed)
        model = cls(support, y[:n].mean(), linear, net, np.zeros(3), np.zeros(3))
        err = y[:, None] - model.predict(x)
        model.limits = err.max(0)
        model.validation_rmse = np.sqrt(np.mean(err[n:] ** 2, axis=0))
        return model

    def options(self, image, prior):
        if prior.any():
            return [prior] * len(self.names)
        result = [np.zeros_like(prior) for _ in self.names]
        for p, crop in crops(image, self.support):
            row = measure(crop)
            if row is None:
                continue
            x, second, peaks = row
            if len(peaks) < 2:
                continue
            votes = second - self.predict(x[None])[0] > self.limits
            if votes.any():
                for _, xy in peaks:
                    proposal = pit.outline(crop, xy, p, self.support.scale, prior.shape)
                    for mask, keep in zip(result, votes, strict=True):
                        if keep:
                            mask |= proposal
        return result
