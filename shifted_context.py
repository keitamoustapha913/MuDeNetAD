"""Verify the strongest neural response against nearby healthy reference patches."""

import cv2 as cv
import numpy as np

from patch_context import reduce_image

RADII = (2, 4, 8)


def error(bank, image, peak, radius, shift=7):
    """Third-smallest per-image RMS discrepancy over nearby translations."""
    border = radius + shift
    if len(bank) < 3 or min(image.shape[:2]) <= 2 * border:
        raise ValueError("Insufficient examples or spatial support")
    y, x = (
        int(np.clip(i, border, size - border - 1))
        for i, size in zip(peak, image.shape[:2], strict=True)
    )
    patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
    tiles = bank[:, y - border : y + border + 1, x - border : x + border + 1]
    costs = np.array(
        [cv.matchTemplate(tile, patch, cv.TM_SQDIFF).min() for tile in tiles]
    )
    return float(np.sqrt(max(0, np.partition(costs, 2)[2]) / patch.size))


def distances(bank, image, field):
    peak = np.unravel_index(field.argmax(), field.shape)
    small = reduce_image(image)
    return [error(bank, small, peak, r) for r in RADII]


def limits(valid):
    samples = np.asarray(valid)
    if (
        samples.ndim != 2
        or samples.shape[1] != 3
        or len(samples) < 2
        or not np.isfinite(samples).all()
        or (samples < 0).any()
    ):
        raise ValueError("Invalid calibration")
    second, first = np.partition(samples, -2, axis=0)[-2:]
    return first, first + (first - second)


class ShiftedReview:
    """Check all three patch sizes at the strongest contextual response."""

    def __init__(self, train, valid, nets=None):
        from dense_rescue import ratios
        from patch_context import PatchContext

        self.bank = np.stack([reduce_image(im) for im in train])
        self.nets = (
            nets
            if nets is not None
            else [PatchContext(self.bank, seed) for seed in [42, 7]]
        )
        fields, self.scale = ratios(np.stack([self.neural(im) for im in valid]))
        self.calibration = [
            distances(self.bank, im, field)
            for im, field in zip(valid, fields, strict=True)
        ]
        _, self.cutoff = limits(self.calibration)

    def neural(self, image):
        from dense_rescue import dense_scores

        small = reduce_image(image)
        scores = np.minimum.reduce([dense_scores(net, small) for net in self.nets])
        return cv.GaussianBlur(np.logaddexp(scores, 0) ** 2, (3, 3), 0.75)

    def candidate(self, image):
        from dense_rescue import region

        field = self.neural(image) / self.scale
        return region(field, image.shape[:2]), distances(self.bank, image, field)

    def review(self, image, base):
        if base.shape != image.shape[:2] or base.dtype != np.bool_:
            raise ValueError("Expected binary base mask")
        if base.any():
            return base
        mask, dist = self.candidate(image)
        return mask if np.all(np.asarray(dist) > self.cutoff) else base
