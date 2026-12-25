"""Refine mobile damage masks with multiscale predictions of compact centers."""

import cv2 as cv
import numpy as np
import torch

from .mobile_parts import gray_grid


@torch.no_grad()
def proposals(network, image, parts):
    """Reuse the normal-size network on successively smaller views of the scene."""
    grid = gray_grid(image)
    rows = []
    for scale in (1.6, 2.0, 2.5, 3.0, 3.5):
        small = cv.resize(
            grid, None, fx=1 / scale, fy=1 / scale, interpolation=cv.INTER_AREA
        )
        high = small - cv.GaussianBlur(small, (0, 0), 5)
        inputs = np.stack([small, high * 1.6 + 100])
        for response in network(torch.from_numpy(inputs)).numpy():
            cell = image.shape[1] / response.shape[1]
            for p in parts:
                cv.circle(
                    response, tuple(np.rint(p[:2] / cell - 0.5).astype(int)), 3, -20, -1
                )
            response[:6] = response[-6:] = -20
            response[:, :6] = response[:, -6:] = -20
            _, value, _, (x, y) = cv.minMaxLoc(response)
            rows.append([value, (x + 0.5) * cell, (y + 0.5) * cell])
    return np.array(rows)


def cluster(rows, radius):
    """Aggregate nearby network evidence without counting negative predictions."""
    positive = rows[:, 0].clip(0)
    centers = rows[:, 1:]
    nearby = np.linalg.norm(centers[None] - centers[:, None], axis=2) < round(radius)
    weights = nearby * positive[None]
    best = weights[weights.sum(1).argmax()]
    if not best.any():
        return None
    return best.sum(), np.average(centers, axis=0, weights=best)


def boundaries(image, center, radius):
    """Estimate two nested edges near a proposed center, allowing incomplete arcs."""
    gray = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (5, 5), 1)
    y, x = np.mgrid[-9:10:2, -9:10:2]
    candidates = center + np.stack([x, y], 2).reshape(-1, 2)
    theta = np.arange(80) * np.pi / 40
    axes = np.stack([np.cos(theta), np.sin(theta)], -1)
    offset = axes[None] * np.arange(round(radius * 4.8))[:, None, None]
    grid = candidates[:, None, None] + offset
    values = (
        cv.remap(
            gray, np.float32(grid.reshape(-1, len(axes), 2)), None, cv.INTER_LINEAR
        )
        .reshape(len(candidates), -1, len(axes))
        .astype("f")
    )
    grad = values[:, 4:] - values[:, :-4]
    distances = np.arange(grad.shape[1]) + 2
    up = (grad / 45).clip(0, 1).mean(2)
    up[:, distances < 0.7 * radius] = 0
    up[:, distances > 2.6 * radius] = 0
    down = (-grad / 32).clip(0, 1).mean(2)
    rise = up.argmax(1)
    down[distances[None] < distances[rise, None] + 0.42 * radius] = 0
    fall = down.argmax(1)
    score = up.max(1) * np.sqrt(down.max(1))
    j = score.argmax()
    return score[j], candidates[j], distances[rise[j]], distances[fall[j]]


class MobileScale:
    @classmethod
    def learn(cls, mobile, validation):
        if mobile.radius < 3 or min(gray_grid(validation[0]).shape) < 48:
            return None
        self = cls()
        self.network = mobile.network
        self.radius = mobile.radius
        self.limit = max(
            self.response(im, mobile.locate(im)[:-1])[0] for im in validation
        )
        return self

    def response(self, image, parts):
        peak = cluster(proposals(self.network, image, parts), self.radius)
        if peak is None:
            return 0, None
        evidence, center = peak
        quality, center, inner, outer = boundaries(image, center, self.radius)
        if inner <= self.radius or outer <= inner or quality < 0.45:
            return 0, None
        area = (outer**2 - inner**2) / self.radius**2
        return float(evidence * quality * area), (center, inner, outer)

    def refine(self, image, parts):
        score, fit = self.response(image, parts)
        if fit is None or score <= self.limit:
            return None
        (x, y), inner, outer = fit
        yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
        distance = np.hypot(xx - x, yy - y)
        return (distance >= inner) & (distance <= outer)

    def consensus(self, image, mobile):
        """Require a majority of eight aligned views to support the same pixels."""
        votes = np.zeros(image.shape[:2], np.uint8)
        for flip in (False, True):
            source = image[:, ::-1] if flip else image
            for turn in range(4):
                view = np.ascontiguousarray(np.rot90(source, turn))
                mask = self.refine(view, mobile.locate(view)[:-1])
                if mask is not None:
                    restored = np.rot90(mask, -turn)
                    votes += restored[:, ::-1] if flip else restored
        agreed = votes > 4
        return agreed if agreed.any() else None
