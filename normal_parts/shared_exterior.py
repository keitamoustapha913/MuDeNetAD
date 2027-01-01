"""Find intrusions starting outside the learned material region."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_imprint as previous
from .shared_variants import Variants, register


def channels(x):
    return np.dstack([x.mean(2), x[:, :, 2] - x[:, :, 1], x[:, :, 1] - x[:, :, 0]])


def reference(values):
    return values.mean(0), values.std(0) + [12, 8, 8]


def departure(x, ref):
    mean, scale = ref
    z = (x - mean) / scale
    return np.maximum(z[:, :, 0], np.linalg.norm(z[:, :, 1:], axis=2))


def connected(score, starts, threshold):
    rough = cv.morphologyEx(
        (score > threshold).astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B")
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(rough)
    return (
        (labels > 0)
        & np.isin(labels, np.unique(labels[starts]))
        & (stats[:, 4] > 10)[labels]
    )


@dataclass
class Exterior:
    model: Variants
    common: tuple
    refs: list
    outside: np.ndarray
    anchor: np.ndarray
    nearby: np.ndarray
    limit: float

    @classmethod
    def learn(cls, parts, images, valid):
        if parts is None:
            return None
        values = np.stack([channels(register(im)[0]) for im in images])
        common = reference(values)
        outside = cv.dilate(parts.body, np.ones((9, 9), "B")) == 0
        anchor = outside & (common[0][:, :, 0] > 20)
        if not anchor.any():
            return None
        nearby = cv.dilate(anchor.astype("B"), np.ones((51, 51), "B")) > 0
        ids = parts.model.labels
        refs = [reference(values[ids == g]) for g in np.unique(ids)]
        model = cls(parts.model, common, refs, outside, anchor, nearby, 0)
        model.limit = 1.5 * max(
            model.peaks(x).max()
            for x in [*values, *(channels(register(v)[0]) for v in valid)]
        )
        return model

    def peaks(self, x):
        return cv.blur(departure(x, self.common) * self.outside, (3, 3)) * self.anchor

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "outside", "unverified", "complete"), prior)
        im, shift = register(image)
        x = channels(im)
        starts = self.peaks(x) > self.limit
        if not starts.any():
            return result
        _, _, label, _, error = self.model.scores(im)
        score = departure(x, self.refs[label]) * self.nearby

        def restore(mask):
            return (
                cv.resize(
                    np.roll(mask.astype("B"), -np.array(shift), axis=(0, 1)),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )

        mask = connected(score, starts, 0.4 * self.limit)
        if not mask.any():
            return result
        result["unverified"] = restore(mask)
        if error <= self.model.local_limit:
            result["complete"] = result["unverified"]
            result["outside"] = restore(mask & self.outside)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    exterior: Exterior | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Exterior.learn(base.base.base.base.placements, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.exterior is None
            else self.exterior.options(image, prior)["complete"]
        )
