"""Learn a stable amount of visible material outside recurring mobile matches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .shared_mobile_templates import Space


def profiles(image, points, space):
    """Count pixels above each intensity threshold at several boundary margins."""
    r = space.radius
    channels = (
        cv.absdiff(image, cv.GaussianBlur(image, (0, 0), 1)),
        cv.subtract(image, cv.GaussianBlur(image, (0, 0), r)),
        image,
        np.maximum(0, image - space.mean).astype("B"),
    )
    result = []
    for margin in (0, r // 2, r):
        width = 2 * margin + 1
        mask = cv.erode(space.region.astype("B"), np.ones((width, width), "B"))
        for point in points:
            if point[2] >= 0:
                cv.circle(mask, tuple(point[:2].astype(int)), r, 0, -1)
        keep = mask > 0
        for channel in channels:
            hist = np.bincount(channel[keep], minlength=256)
            result.append(hist[::-1].cumsum()[::-1])
    return np.stack(result)


def candidates(train, space):
    # Exclude tiny regions and thresholds that mainly measure the background.
    average = train.mean(0)
    indices = []
    for row in average:
        ids = np.flatnonzero((row > space.radius**2) & (row < space.region.sum() * 0.1))
        indices.append(ids[:: max(1, len(ids) // 15)])
    return np.concatenate([ids + i * 256 for i, ids in enumerate(indices)])


def optimize(values, steps=250):
    """Positive weights summing to one prevent a zero-output solution."""
    a = torch.tensor(values, dtype=torch.float32)
    weights = torch.zeros(a.size(1), requires_grad=True)
    opt = torch.optim.Adam([weights], lr=0.05)
    for _ in range(steps):
        totals = a @ weights.softmax(0)
        loss = totals.var()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights.detach().softmax(0).numpy()


@dataclass
class Remainder:
    space: Space
    count: int
    indices: np.ndarray
    means: np.ndarray
    weights: np.ndarray
    minimum: float

    @classmethod
    def fit(cls, space, count, train, valid, mode="learned"):
        ids = candidates(train, space)
        if not len(ids):
            return None
        values = train.reshape(len(train), -1)[:, ids]
        means = values.mean(0)
        normal = values / means
        if mode == "learned":
            weights = optimize(normal)
        elif mode == "single":
            weights = np.zeros(len(ids))
            weights[normal.std(0).argmin()] = 1
        elif mode == "equal":
            weights = np.full(len(ids), 1 / len(ids))
        else:
            raise ValueError(mode)
        model = cls(space, count, ids, means, weights, 0.0)
        scores = model.scores(np.concatenate([train, valid]))
        model.minimum = float(scores.min())
        return model

    def scores(self, bank):
        selected = bank.reshape(len(bank), -1)[:, self.indices]
        return ((selected / self.means) * self.weights).sum(1)

    def missing(self, image, points):
        sample = profiles(image, points[: self.count], self.space)
        return bool(self.scores(sample[None])[0] < self.minimum)
