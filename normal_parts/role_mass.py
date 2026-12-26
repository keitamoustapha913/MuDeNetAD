"""Fit spatial ownership by stabilizing foreground mass across normal images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .landmark_support import CenterColor, field
from .landmark_targets import correspondence


def partition(shape, centers, bias):
    y, x = np.ogrid[: shape[0], : shape[1]]
    cost = np.stack(
        [
            (x - u) ** 2 + (y - v) ** 2 - b
            for (u, v), b in zip(centers, bias, strict=True)
        ]
    )
    return cost.argmin(0).astype(np.uint8) + 1


def fit_partition(maps, centers, *, steps=250):
    """Learn a linear soft assignment per role, initialized at nearest centers."""
    scale = np.median(
        np.sort(np.linalg.norm(centers[:, None] - centers, axis=-1), axis=1)[:, 1]
    )
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Expected distinct spatial roles")
    height, width = maps.shape[1:]
    y, x = np.mgrid[:height, :width]
    observations = torch.FloatTensor(maps.reshape(len(maps), -1))
    grid = torch.FloatTensor((np.stack([x, y], -1).reshape(-1, 2) + 0.5) * 4 / scale)
    initial = torch.FloatTensor(centers / scale)
    positions = initial.clone().requires_grad_()
    bias = torch.zeros(len(centers), requires_grad=True)
    optimizer = torch.optim.Adam([positions, bias], lr=0.006)
    active = observations.sum(0) > 0
    grid, observations = grid[active], observations[:, active]
    for i in range(steps):
        logits = 2 * grid @ positions.T - positions.square().sum(-1) + bias
        weights = (logits * (24 + 36 * i / steps)).softmax(1)
        area = observations @ weights
        residual = area / area.mean(0).clamp_min(0.01) - 1
        loss = residual.square().mean() + 0.01 * (
            (positions - initial).square().mean() + bias.square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return positions.detach().numpy() * scale, bias.detach().numpy() * scale**2


def shift(image, offset):
    transform = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
    return cv.warpAffine(image, transform, image.shape[1::-1], flags=cv.INTER_NEAREST)


def aligned(offset, mass):
    height, width = mass.shape
    return cv.resize(
        shift(mass, -offset), (width // 4, height // 4), interpolation=cv.INTER_AREA
    )


def measure(labels, mass, count):
    return np.bincount(labels.ravel(), weights=mass.ravel(), minlength=count + 1)[1:]


@dataclass
class Assignment:
    labels: np.ndarray
    typical: np.ndarray
    low: float
    high: float

    @classmethod
    def fit(cls, labels, records, count):
        areas = np.stack(
            [measure(shift(labels, offset), mass, count) for offset, mass in records]
        )
        typical = np.median(areas, 0)
        if (typical <= 0).any():
            return None
        ratios = areas / typical
        return cls(labels, typical, float(ratios.min()), float(ratios.max()))

    def observe(self, offset, mass):
        labels = shift(self.labels, offset)
        return labels, measure(labels, mass, len(self.typical)) / self.typical

    def threshold(self, validation_max):
        # The smallest doubled training observation must exceed all normal
        # observations. A cropped validation image can lose mass.
        normal = max(self.high, validation_max)
        double = 2 * self.low
        return (normal + double) / 2 if double > normal else None


def repeat_support(records):
    """Keep separate visitation maps for alternating normal photographs."""
    seen = np.zeros((2, *records[0][1].shape), np.uint8)
    for i, (offset, mass) in enumerate(records):
        seen[i % 2] |= shift(np.uint8(mass > 0), -offset)
    return seen.astype(bool)


@dataclass
class RoleMass:
    frame: object
    table: np.ndarray
    assignments: dict
    seen: np.ndarray | None = None

    def features(self, image):
        return self.frame.estimate(image), np.maximum(field(self.table, image) - 0.5, 0)

    @classmethod
    def fit(cls, scan, train, rows, radius, seed, *, table=None):
        points = correspondence(rows[:, :-1, :2])
        centers = points.mean(0)
        if table is None:
            with torch.random.fork_rng(devices=[]):
                table = CenterColor.learn(
                    train, points, radius * max(train.shape[1:3]) / 96, seed
                ).table()
        model = cls(scan.frame, table, {})
        records = [model.features(im) for im in train]
        model.seen = repeat_support(records)
        maps = np.stack([aligned(*record) for record in records])
        learned = fit_partition(maps, centers)
        for name, (locations, bias) in {
            "nearest": (centers, np.zeros(len(centers))),
            "learned": learned,
        }.items():
            labels = partition(train.shape[1:3], locations, bias)
            model.assignments[name] = Assignment.fit(labels, records, len(centers))
        return model

    def calibrate(self, images):
        maxima = {name: 0.0 for name in self.assignments}
        for image in images:
            features = self.features(image)
            for name, model in self.assignments.items():
                if model is not None:
                    maxima[name] = max(
                        maxima[name], float(model.observe(*features)[1].max())
                    )
        return {
            name: None
            if model is None
            else {
                "low": model.low,
                "high": model.high,
                "validation": maxima[name],
                "limit": model.threshold(maxima[name]),
            }
            for name, model in self.assignments.items()
        }

    def masks(self, image, limits):
        offset, mass = self.features(image)
        results = {}
        for name, model in self.assignments.items():
            if model is None or limits[name]["limit"] is None:
                continue
            labels, ratios = model.observe(offset, mass)
            extra = ratios > limits[name]["limit"]
            results[name] = (
                np.r_[False, extra][labels] & (mass > 0),
                np.flatnonzero(extra).tolist(),
            )
        return results

    def footprints(self, image, absent, extra):
        """Use learned regions to restrict the area where missing parts can move."""
        offset = self.frame.estimate(image)
        regions = np.isin(self.assignments["learned"].labels, np.asarray(absent) + 1)
        result = {}
        for name, support in (
            ("whole", regions),
            ("once", regions & self.seen.any(0)),
            ("repeat", regions & self.seen.all(0)),
        ):
            result[name] = extra | (shift(np.uint8(support), offset) > 0)
        return result
