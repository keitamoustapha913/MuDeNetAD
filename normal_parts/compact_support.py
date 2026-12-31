"""Estimate class footprints by aligning the parts found in healthy images."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import mobile_counts as counts


def patch(image, point):
    return cv.getRectSubPix(image, (41, 41), tuple(map(float, point[:2])))


def align(view, template):
    score = cv.matchTemplate(view.astype("f"), template, cv.TM_CCOEFF_NORMED)
    return cv.minMaxLoc(score)[3]


def footprint(views):
    # Allow one detector stride of translation in either direction.
    mean = views[:, 4:-4, 4:-4].mean(0).astype("f")
    for _ in range(3):
        aligned = []
        for view in views:
            x, y = align(view, mean)
            aligned.append(view[y : y + 33, x : x + 33])
        mean = np.mean(aligned, 0).astype("f")
    _, mask = cv.threshold(mean.astype("B"), 0, 1, cv.THRESH_OTSU)
    return mean, mask


def extra(labels, expected):
    delta = np.bincount(labels, minlength=len(expected)) - expected
    if delta.min() < 0 or delta.sum() != 1:
        return None
    return int(delta.argmax())


@dataclass
class Support:
    inventory: object
    expected: np.ndarray
    templates: list

    @classmethod
    def fit(cls, train, inventory, k):
        if inventory is None:
            return None
        cal = inventory.calibration
        images = np.stack([inventory.resize(im) for im in train])
        points = counts.scan(cal[0], images, 6)
        probs = cal[1](counts.patches(images, points))
        labels = probs[:, :k].argmax(2)
        modes = Counter(
            tuple(np.bincount(row, minlength=probs.shape[-1])) for row in labels
        )
        expected = np.array(modes.most_common(1)[0][0])
        if not expected.all():
            return None
        templates = []
        for label in range(len(expected)):
            views = np.stack(
                [
                    patch(images[i], points[i, j])
                    for i, j in np.argwhere(labels == label)
                ]
            )
            templates.append(footprint(views))
        return cls(inventory, expected, templates)

    def propose(self, image):
        cal = self.inventory.calibration
        gray = self.inventory.resize(image)
        points = counts.scan(cal[0], gray[None], 6)
        k = int(self.expected.sum())
        n = int((points[0, :, 2] > cal[2]["threshold"]).sum())
        if n != k + 1 or points[0, k, 2] <= cal[4]:
            return None
        labels = cal[1](counts.patches(gray[None], points))[0, :n].argmax(1)
        label = extra(labels, self.expected)
        if label is None:
            return None
        mean, mask = self.templates[label]
        out = np.zeros_like(gray)
        for point in points[0, :n][labels == label]:
            u, v = align(patch(gray, point), mean)
            x, y = np.int32(point[:2]) + [u - 20, v - 20]
            if x < 0 or y < 0 or x + 33 > gray.shape[1] or y + 33 > gray.shape[0]:
                return None
            out[y : y + 33, x : x + 33] |= mask
        return cv.resize(out, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
