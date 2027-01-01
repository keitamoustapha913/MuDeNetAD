"""Revisit broad warnings using aligned print and local color evidence."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_exterior as previous
from .shared_discoloration import Discoloration, features
from .shared_imprint import Imprint
from .shared_variants import register


def trim(values, mask):
    """Keep the strong core only when a weak fringe dominates the candidate."""
    if not mask.any():
        return mask
    direction = np.median(values[mask], axis=0)
    strength = values @ direction
    peak = np.percentile(strength[mask], 90)
    if peak <= 0 or np.median(strength[mask]) >= 0.6 * peak:
        return mask
    return mask & (strength >= 0.4 * peak)


@dataclass
class Review:
    imprint: Imprint
    color: Discoloration

    @classmethod
    def from_base(cls, base):
        imprint = base.base.imprint
        color = base.base.base.discoloration
        if imprint is None or color is None:
            return None
        return cls(imprint, color)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "print", "color", "complete"), prior)
        count = prior.sum()
        if not count:
            return result
        x, shift = register(image)
        model = self.imprint.model
        g, n, t, d, e = model.scores(x)
        if not g == n == t or e > model.local_limit:
            return result
        if d <= model.limit:
            area = max(np.prod(ref.box[2:] * 4) for ref in self.imprint.refs)
            if count > 0.5 * area:
                local = self.imprint.options(image, np.zeros_like(prior))["complete"]
                if 0 < local.sum() < count / 8:
                    result["print"] = result["complete"] = local
            return result
        region = self.color.parts.surrounding(x) > 0
        mask = (
            np.roll(
                cv.resize(
                    prior.astype("B"), x.shape[1::-1], interpolation=cv.INTER_NEAREST
                ),
                shift,
                axis=(0, 1),
            )
            > 0
        )
        if not mask.any() or mask.sum() > region.sum() / 2:
            return result
        response = self.color.maps(x, region, t)[1]
        if (response > 0.8).sum() <= self.color.limits[1] or (
            mask & (response > 0.5)
        ).sum() < 0.85 * mask.sum():
            return result
        values = features(x, region, *self.color.refs[t])[:, :, 6:9]
        core = trim(values, mask)
        if not np.array_equal(core, mask):
            restored = (
                cv.resize(
                    np.roll(core.astype("B"), -np.array(shift), axis=(0, 1)),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            if (prior & restored).any():
                result["color"] = result["complete"] = prior & restored
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    review: Review | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Review.from_base(base))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.review is None
            else self.review.options(image, prior)["complete"]
        )
