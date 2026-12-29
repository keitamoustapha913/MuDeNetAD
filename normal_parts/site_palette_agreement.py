"""Confirm transferred warnings using colors observed in similar surroundings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_pooled_patch import Envelope, examples, scores, transfer


def confirmed_region(local, threshold, neural, limit):
    """Require a local crossing near the neural maximum, then follow connected support."""
    mask = np.zeros(local.shape, bool)
    if neural.max() <= limit or local.max() <= threshold:
        return mask
    peak = np.unravel_index(neural.argmax(), neural.shape)
    y, x = peak
    seed = np.zeros_like(mask)
    seed[max(y - 5, 0) : y + 6, max(x - 5, 0) : x + 6] = True
    seed &= local > threshold
    if not seed.any():
        return mask
    _, labels = cv.connectedComponents((local > threshold / 4).astype(np.uint8))
    return np.isin(labels, np.unique(labels[seed]))


@dataclass
class Agreement:
    reference: Envelope
    network: object
    local_limit: float
    neural_limit: float

    @staticmethod
    def source(images, seed):
        reference = Envelope.learn(images[:-48])
        return examples(reference, images[-48:], seed, paired=True)

    @classmethod
    def learn(cls, train, validation, sources, target, seed):
        network = transfer(sources, target, seed)
        reference = Envelope.learn(train[:-48], surround=True, relative=True)
        local_limit = 0
        neural_limit = -np.inf
        for image in train[-48:]:
            local_limit = max(
                local_limit, cv.blur(reference.inputs(image)[:, :, 16], (3, 3)).max()
            )
        for image in validation:
            local, neural = cls.responses(reference, network, image)
            local_limit = max(local_limit, local.max())
            neural_limit = max(neural_limit, neural.max())
        if not np.isfinite(neural_limit):
            raise ValueError("Need healthy validation images")
        return cls(reference, network, local_limit, neural_limit)

    @staticmethod
    def responses(reference, network, image):
        x = reference.inputs(image)
        local = cv.blur(x[:, :, 16], (3, 3))
        _, neural = scores(np.delete(x, 16, axis=-1), network)
        return local, neural

    def predict(self, image, prior, *, spatial_only=False):
        if prior.any():
            return prior
        local, neural = self.responses(self.reference, self.network, image)
        region = confirmed_region(
            local,
            self.local_limit,
            neural,
            -np.inf if spatial_only else self.neural_limit,
        )
        return (
            cv.resize(
                region.astype(np.uint8),
                prior.shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
