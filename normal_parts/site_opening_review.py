"""Review conflicting locations using exterior appearance and patch context."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_exterior, site_ripple
from .site_conflict import exposure


def evidence(exposed, context):
    """Measure patch surprise where exposed background is most convincing."""
    y, x = np.unravel_index(exposed.argmax(), exposed.shape)
    # site_ripple samples the central pixel of each five-pixel cell.
    row = min(y // 5, context.shape[0] - 1)
    col = min(x // 5, context.shape[1] - 1)
    return float(exposed[y, x] * context[row, col]), (y, x)


def competing_region(context, point, prior):
    field = cv.resize(context, prior.shape[::-1])
    _, labels = cv.connectedComponents(np.uint8(field > field.max() / 8))
    peak = labels.flat[field.argmax()]
    if not peak or labels[point] != peak:
        return prior
    candidate = labels == peak
    if candidate.sum() >= prior.sum() or (candidate & prior).any():
        return prior
    return candidate


@dataclass
class OpeningReview:
    outside: tuple
    patches: tuple
    limit: float = 0.0

    @classmethod
    def learn(cls, compact, train, validation, seed):
        if not len(train) or not len(validation):
            return None
        outside = site_exterior.learn_background(train, seed, compact.population.radius)
        if outside is None:
            return None
        samples = np.stack([site_ripple.describe(im)[::2, ::2] for im in train])
        with torch.random.fork_rng(devices=[]):
            model = cls(outside, site_ripple.fit(samples, seed))
        for image in validation:
            reading = model.measure(image)
            if reading is None:
                return None
            model.limit = max(model.limit, reading[0])
        return model

    def measure(self, image):
        pair = site_exterior.signal(image, self.outside)
        if pair is None:
            return None
        context = site_ripple.score(self.patches, site_ripple.describe(image))
        score, point = evidence(exposure(*pair), context)
        return score, point, context

    def predict(self, image, prior):
        if not prior.any():
            return prior
        reading = self.measure(image)
        if reading is None or reading[0] <= self.limit:
            return prior
        _, point, context = reading
        return competing_region(context, point, prior)
