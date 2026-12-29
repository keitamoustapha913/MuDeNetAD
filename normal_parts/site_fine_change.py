"""Learn to recognize unusual fine detail relative to nearby healthy examples."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_range_boundary import fit_samples, marked


def detail(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv.GaussianBlur(gray, (0, 0), 0.8)


def nearby(z):
    return cv.dilate(z, np.ones((21, 21), np.uint8))


def inputs(z, reference):
    excess = np.maximum(z - reference, 0)
    context = [cv.blur(a, (w, w)) for w in (3, 7, 13) for a in (z, excess)]
    return np.dstack([z, reference, excess, *context])


def sample(values, mask, rng):
    pool = values[mask] if mask.any() else values.reshape(-1, 9)
    return pool[rng.integers(len(pool), size=384)]


@dataclass
class FineChange:
    mean: np.ndarray
    scale: np.ndarray
    reference: np.ndarray
    net: nn.Module | None = None
    limit: float = np.inf

    def strength(self, image):
        z = abs(detail(image) - self.mean) / self.scale
        return cv.blur(z, (3, 3))

    def examples(self, images, seed):
        rng = np.random.default_rng(seed)
        groups = []
        for image in images:
            z = self.strength(image)
            changed, mask = marked(image, rng)
            normal = inputs(z, self.reference)
            synthetic = inputs(self.strength(changed), self.reference)
            groups.append(
                np.stack(
                    [
                        sample(normal, z > 0, rng),
                        sample(normal, z > 2, rng),
                        sample(synthetic, mask, rng),
                    ]
                )
            )
        return np.concatenate(groups, axis=1)

    @torch.no_grad()
    def score(self, z, reference):
        valid = z > 0.5
        x = torch.from_numpy(inputs(z, reference)[valid])
        logits = np.full(z.shape, -5, np.float32)
        logits[valid] = self.net(x).flatten().numpy().clip(-5)
        return cv.blur(logits, (3, 3))

    @classmethod
    def learn(cls, train, validation, seed):
        if not len(train) or len(validation) < 2:
            raise ValueError("Need training photos and at least two calibration photos")
        total = squares = 0
        for image in train:
            z = detail(image)
            total = total + z
            squares = squares + z * z
        mean = total / len(train)
        scale = np.sqrt(np.maximum(squares / len(train) - mean * mean, 0)) + 1
        model = cls(mean, scale, np.zeros_like(mean))
        for image in train:
            np.maximum(model.reference, model.strength(image), out=model.reference)
        model.reference = nearby(model.reference)
        model.net = fit_samples(model.examples(train[-60:], seed), seed)
        model.calibrate(validation)
        return model

    def calibrate(self, validation):
        # Keep the largest two responses per location so each calibration
        # image can be excluded from its own reference, including tied peaks.
        first = self.reference.copy()
        second = self.reference.copy()
        for image in validation:
            z = nearby(self.strength(image))
            np.maximum(second, np.minimum(first, z), out=second)
            np.maximum(first, z, out=first)
        peaks = []
        for image in validation:
            z = self.strength(image)
            other = np.where(nearby(z) == first, second, first)
            peaks.append(self.score(z, other).max())
        self.limit = max(1.0, 2 * float(np.percentile(peaks, 95)))
        self.reference = first

    def predict(self, image, prior):
        if prior.any():
            return prior
        score = self.score(self.strength(image), self.reference)
        strong = score > self.limit
        if not strong.any():
            return prior
        _, labels = cv.connectedComponents((score > 1).astype(np.uint8))
        return np.isin(labels, np.unique(labels[strong]))
