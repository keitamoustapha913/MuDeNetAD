"""Measure directional shadows relative to normal variation within learned types."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .crease_trace import fit, frame, sample, trace
from .rim import segment
from .spot_context import SpotDetector, spots
from .surface_relief import crops


def grid():
    along, across = np.meshgrid(np.arange(-14, 15, 2), [-4, 0, 4])
    t = np.arange(24)[:, None, None] * np.pi / 24
    x = along * np.cos(t) - across * np.sin(t)
    y = along * np.sin(t) + across * np.cos(t)
    return np.float32(np.stack([x, y], 3) + 20).reshape(-1, 15, 2)


GRID = grid()


def contrast(patch):
    view = (
        cv.remap(cv.blur(patch, (3, 3)), GRID, None, cv.INTER_LINEAR)
        .reshape(24, 3, 15, 3)
        .astype("f")
    )
    d = np.minimum(view[:, 0], view[:, 2]) - view[:, 1]
    return d.mean(1) / (8 + d.std(1))


@dataclass
class CreaseContext:
    inventory: object
    radius: float
    channels: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    limits: dict
    net: object

    @classmethod
    def learn(cls, inventory, radius, train, val, rows, seed):
        def collect(images, key):
            return [
                (k, a.mean((0, 1)), contrast(a).max(0))
                for im, row in zip(images, rows[key], strict=True)
                for a, k, _ in spots(im, row, inventory, radius)
            ]

        samples = collect(train, "train")
        n = len(samples)
        types = range(len(inventory.expected))
        if {k for k, _, _ in samples} != set(types):
            return None
        samples.extend(collect(val, "val"))
        ids, colors, values = map(np.asarray, zip(*samples, strict=True))
        channels = np.array([colors[:n][ids[:n] == k].mean(0).argmax() for k in types])
        v = values[np.arange(len(ids)), channels[ids]]
        sets = [v[:n][ids[:n] == k] for k in types]
        mean = np.array([a.mean() for a in sets])
        scale = np.array([a.std() for a in sets]).clip(1e-6)
        limits = {
            "global": float(v.max()),
            "within": [float(v[ids == k].max()) for k in types],
            "standard": float(((v - mean[ids]) / scale[ids]).max()),
        }
        rng = np.random.default_rng(seed)
        views = [
            sample(view, frame((63.5, 63.5), rng.uniform(0, np.pi), 1))
            for im, row in zip(train, rows["train"], strict=True)
            for view in crops(im, row[:-1], radius)
        ]
        return cls(inventory, radius, channels, mean, scale, limits, fit(views, seed))

    def proposals(self, image, row):
        found = list(spots(image, row, self.inventory, self.radius))
        if not found:
            return {}, []
        patches, ids, centers = zip(*found, strict=True)
        ids = np.asarray(ids)
        values = np.stack(
            [
                contrast(a)[:, self.channels[k]]
                for a, k in zip(patches, ids, strict=True)
            ]
        )
        v = values.max(1)
        z = (v - self.mean[ids]) / self.scale[ids]
        masks = {}
        for name, margin in [
            ("global", v - self.limits["global"]),
            ("within", v - np.asarray(self.limits["within"])[ids]),
            ("standard", z - self.limits["standard"]),
        ]:
            if margin.max() <= 0:
                continue
            j = margin.argmax()
            center = np.rint(centers[j]).astype(int)
            a = values[j].argmax() * np.pi / 24
            delta = np.array([np.cos(a), np.sin(a)]) * self.radius / 64

            def line(length, width, center=center, delta=delta):
                m = np.zeros(image.shape[:2], "uint8")
                p, q = np.rint(
                    [center - length * delta, center + length * delta]
                ).astype(int)
                cv.line(
                    m, tuple(p), tuple(q), 1, max(1, round(width * self.radius / 64))
                )
                return m > 0

            masks[name] = line(14, 6)
            if name == "standard":
                scores = trace(self.net, image, center, a, self.radius / 64)
                masks["trace"] = scores > -2
                masks["strict"] = scores > 0
                masks["extended"] = line(28, 8)
                masks["color"] = segment(
                    image, center, max(1, round(self.radius * 20 / 64))
                )[1]
        return masks, centers


@dataclass
class CreaseDetector:
    prior: object
    detector: object = None
    model: CreaseContext | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .growth_calibration import CalibratedGrowth

        prior = CalibratedGrowth.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, SpotDetector):
            stage = stage.prior
        if stage.model is None:
            return cls(prior)
        rows = {
            key: np.stack([np.column_stack(stage.detector.locate(im)) for im in images])
            for key, images in (("train", train), ("val", val))
        }
        model = CreaseContext.learn(
            stage.model.inventory, stage.model.radius, train, val, rows, seed
        )
        return cls(prior, stage.detector, model)

    def predict(self, image):
        before = self.prior.predict(image)
        if self.model is None or before.any():
            return before
        row = np.column_stack(self.detector.locate(image))
        masks, _ = self.model.proposals(image, row)
        return masks.get("trace", before)
