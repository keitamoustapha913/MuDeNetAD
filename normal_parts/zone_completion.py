"""Estimate absent material by aligning a normal two-channel occupancy template."""

import cv2 as cv
import numpy as np


def layers(image, foreground, threshold):
    bright = image.max(2) > threshold
    return np.stack([foreground & bright, foreground & ~bright], 2).astype("f")


def canonical(layers, size):
    """Align the major axis and use its skew to resolve the sign ambiguity."""
    y, x = np.nonzero(layers.any(2))
    points = np.column_stack([x, y])
    center = points.mean(0)
    offset = points - center
    axis = np.linalg.eigh(offset.T @ offset)[1][:, -1]
    if np.mean((offset @ axis) ** 3) < 0:
        axis = -axis
    basis = np.stack([axis, axis[::-1] * [-1, 1]])
    affine = np.column_stack([basis, size // 2 - basis @ center])
    return cv.warpAffine(layers, affine, (size, size))


def complete(observed, bank, *, cutoff=0.19):
    """Translate each rotated template to find the best match to visible material."""
    pad = len(bank[0][0]) // 2
    padded = cv.copyMakeBorder(observed, pad, pad, pad, pad, cv.BORDER_CONSTANT)
    best = 0
    expected = np.zeros(padded.shape[:2], "f")
    for template, occupancy in bank:
        score = cv.matchTemplate(padded, template, cv.TM_CCORR)
        value, (x, y) = cv.minMaxLoc(score)[1::2]
        if value > best:
            best = value
            expected.fill(0)
            h, w = occupancy.shape
            expected[y : y + h, x : x + w] = occupancy
    return (expected[pad:-pad, pad:-pad] > cutoff) & ~observed.any(2)


class ZoneCompletion:
    @classmethod
    def learn(cls, train, validation, support, boxes):
        self = cls()
        self.support = support
        self.boxes = boxes
        self.minimum = 0.95 * min(support.observe(im)[1].min() for im in validation)
        size = 2 * max(1, round(np.median([max(w, h) for x, y, w, h in boxes]) / 2))
        samples = []
        for image in train[:: max(1, len(train) // 50)]:
            foreground, ratio = support.observe(image)
            for i in np.flatnonzero(abs(ratio - 1) < 0.1):
                x, y, w, h = boxes[i]
                area = np.s_[y : y + h, x : x + w]
                mask = foreground[area] & (support.zones[area] == i + 1)
                if mask.any():
                    samples.append((image[area], mask))
        if not samples:
            return None
        values = np.concatenate([im[m].max(1) for im, m in samples])
        self.threshold = np.median(values) * 0.92
        template = np.mean(
            [canonical(layers(im, m, self.threshold), size) for im, m in samples],
            axis=0,
        )
        # Balance each channel by the energy of its average aligned response.
        energy = (template**2).sum((0, 1))
        weights = energy.max() / energy.clip(min=energy.max() / 10)
        self.bank = []
        for angle in range(0, 360, 5):
            mat = cv.getRotationMatrix2D((size // 2, size // 2), angle, 1)
            rotated = cv.warpAffine(template, mat, (size, size))
            self.bank.append((rotated * weights, rotated.sum(2)))
        return self

    def predict(self, image):
        foreground, ratio = self.support.observe(image)
        i = ratio.argmin()
        # A completely vacant slot supplies no evidence about pose.
        if not 0.1 < ratio[i] < self.minimum:
            return None
        x, y, w, h = self.boxes[i]
        area = np.s_[y : y + h, x : x + w]
        mask = foreground[area] & (self.support.zones[area] == i + 1)
        result = np.zeros_like(foreground)
        result[area] = complete(layers(image[area], mask, self.threshold), self.bank)
        return result if result.any() else None
