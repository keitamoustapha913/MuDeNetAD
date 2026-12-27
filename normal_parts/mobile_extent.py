"""Recheck mobile inventories with independently learned paired endpoints."""

from dataclasses import dataclass

import numpy as np

from .area_landmarks import learn_landmarks
from .moving_length import MovingLength
from .paired_extent import aligned, lengths


def locate(detector, image):
    return np.column_stack(detector.locate(image))


@dataclass
class MobileExtent:
    detector: object
    length: MovingLength
    weakest: float
    spare: float

    @classmethod
    def learn(cls, train, val, seed):
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None or detector.count != 2:
            return None
        rows = {"radius": getattr(detector, "radius", 3)}
        for key, images in (("train", train), ("val", val)):
            rows[key] = np.stack([locate(detector, im) for im in images])
        length = MovingLength.learn(train, val, rows, seed)
        if length is None:
            return None
        return cls.calibrate(detector, length, rows["val"])

    @classmethod
    def calibrate(cls, detector, length, held):
        return cls(
            detector, length, float(held[:, 1, 2].min()), float(held[:, 2, 2].max())
        )

    def rotated_votes(self, image):
        """Count quarter turns where both measured lengths fit the learned pair."""
        model = self.length.model
        votes = 0
        for turn in (1, 2, 3):
            rotated = np.ascontiguousarray(np.rot90(image, turn))
            views, _, _ = self.length.observe(rotated, locate(self.detector, rotated))
            votes += int(model.accepts(lengths(model.net, views[None])[0]))
        return votes

    def measure(self, image):
        row = locate(self.detector, image)
        views, grid, confidence = self.length.observe(image, row)
        model = self.length.model
        observed = lengths(model.net, views[None])[0]
        repairs = model.intervals(observed)
        options = {}
        confirmations = 0
        normal_votes = 0
        if repairs:
            # Seek an independent direction from continuous contrast along the part.
            alt, _ = aligned(image, row[:2], self.length.radius)
            check = lengths(model.net, alt[None])[0]
            confirmations = int(bool(model.intervals(check)))
            normal_votes = self.rotated_votes(image)
            for name in ("raw", "aligned"):
                options[name] = model.project(
                    image.shape[:2],
                    views,
                    grid,
                    observed,
                    repairs,
                    correct=name == "aligned",
                )
        return [
            float(row[1, 2] - self.weakest),
            float(row[2, 2] - self.spare),
            float(confidence - self.length.limit),
            observed.tolist(),
            confirmations,
            normal_votes,
        ], options

    def predict(self, image, prior):
        scores, options = self.measure(image)
        return options.get(choose(scores), prior)


def choose(scores, mode="full"):
    second, extra, _, _, contrast, normal_votes = scores
    if mode == "before":
        return None
    if mode in ("raw", "aligned"):
        return mode
    if second < 0 or extra > 0:
        return None
    if mode in ("contrast", "full") and not contrast:
        return None
    if mode == "full" and normal_votes >= 2:
        return None
    return "aligned"
