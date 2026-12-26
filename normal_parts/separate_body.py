"""Remove texture explained by visible landmarks before segment grouping."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .mobile_texture import features
from .orphan_body import OrphanBody, segments
from .paired_extent import aligned


def clear(field, points, grid, radius):
    residual = field.copy()
    for center, pose in zip(points, grid, strict=True):
        # Trace from each landmark down the supported portion of the axis.
        path = pose[len(pose) // 2]
        line = np.int32(np.rint(path / 2))
        x, y = line.T
        inside = (x >= 0) & (y >= 0) & (x < field.shape[1]) & (y < field.shape[0])
        present = np.zeros(len(path), bool)
        present[inside] = field[y[inside], x[inside]] > 0
        hits = np.flatnonzero(present)
        if not len(hits):
            continue
        runs = np.split(hits, np.where(np.diff(hits) > radius / 4)[0] + 1)
        near = [r for r in runs if np.linalg.norm(path[r[0]] - center) < 2 * radius]
        if near:
            end = max(near, key=len)[-1]
            cv.line(
                residual,
                tuple(np.int32(np.asarray(center) / 2)),
                tuple(line[end]),
                -100,
                round(radius),
            )
    return residual


@dataclass
class SeparateBody:
    body: OrphanBody
    low: float
    high: float

    @classmethod
    def learn(cls, train, val, rows, held, radius, seed):
        body = OrphanBody.learn(train, val, rows, held, radius, seed)
        if body is None:
            return None
        model = cls(body, 0, 0)
        pairs = []
        for image, row in zip(val, held, strict=True):
            pairs.append([model.measure(image, row[:n, :2])[0] for n in (-1, -2)])
        model.low = float(np.quantile(np.array(pairs)[:, 0], 0.95))
        model.high = float(np.quantile(np.array(pairs)[:, 1], 0.05))
        return model

    def measure(self, image, points):
        radius = self.body.radius
        field = self.body.net.raw(features(image)[0])
        _, grid = aligned(image, points, radius)
        lines = segments(clear(field, points, grid, radius), radius)
        return lines[0] if lines else (0, None)

    def inspect(self, image, row):
        return self.measure(image, row[:-2, :2])


@dataclass
class BodyAwareComposition:
    """Ask for independent extension evidence before accepting a shortage."""

    joint: object
    validator: SeparateBody | None
    tip: object = None

    @classmethod
    def learn(cls, train, val, seed, *, joint=None):
        from .surface_envelope import JointComposition

        if joint is None:
            joint = JointComposition.learn(train, val, seed)
        composition = joint.composition
        if composition.route != "mobile" or composition.model.axis is None:
            return cls(joint, None)
        detector = composition.model.detector

        def locate(images):
            return np.stack([np.column_stack(detector.locate(im)) for im in images])

        validator = SeparateBody.learn(
            train,
            val,
            locate(train),
            locate(val),
            composition.model.axis.pose.radius,
            seed,
        )
        return cls(joint, validator)

    def predict(self, image):
        from .orphan_body import project

        if self.validator is None:
            return self.joint.predict(image)
        inventory = self.joint.composition.model
        row = np.column_stack(inventory.detector.locate(image))
        if row[-2, 2] >= inventory.minimum:
            return self.joint.predict(image)
        independent = inventory.compact.predict(image)
        if independent.any():
            return independent
        body = self.validator
        area, ends = body.inspect(image, row)
        if area <= (body.low + body.high) / 2:
            return self.joint.predict(image)
        local = self.joint.surface.masks(image)["global"]
        if self.tip is not None and not local.any():
            return self.tip.masks(image, ends)["hull"]
        return (
            local if local.any() else project(image.shape[:2], ends, body.body.radius)
        )
