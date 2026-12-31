"""Recheck inventories with evidence from elongated parts and surviving fragments."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import mobile_counts as mobile
from . import mobile_recheck as recheck
from . import mobile_spectrum as spectrum


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


@dataclass
class MobileReview:
    resize: object
    calibration: tuple
    count: int
    verifier: tuple
    margin: np.ndarray
    detector: object
    length: float
    radius: float
    minimum: np.ndarray

    @classmethod
    def fit(cls, train, valid, inventory, seed):
        small = np.stack([mobile.gray_image(im) for im in train])
        spec = mobile.discover(small[:64])
        result = spectrum.discover(small, spec)
        if result is None:
            return None
        _, modes, pairs = result
        raw = np.stack([gray(im) for im in train])
        margin = spectrum.margins(small, raw, spec)
        if margin is None:
            return None
        x = np.stack([spectrum.texture(raw[i]) for i in pairs])
        y = np.stack(
            [spectrum.target(rows, small.shape[1:], spec[3]) for rows in pairs.values()]
        )
        net = spectrum.fit(x, y, seed)
        fields = net(np.stack([spectrum.texture(gray(im)) for im in valid]))
        low = np.min([spectrum.evidence(f, modes[-1], spec[3]) for f in fields], 0)
        resize, cal = inventory.resize, inventory.calibration
        images = np.stack([resize(im) for im in train])
        held = np.stack([resize(im) for im in valid])
        verifier = recheck.learn(
            images,
            held,
            mobile.scan(cal[0], images, 6),
            mobile.scan(cal[0], held, 6),
            spec[4],
            cal[2]["classes"],
            cal[3],
            seed,
            cal[2].get("expected"),
            cal[2].get("normalize", False),
        )
        return cls(resize, cal, spec[4], verifier, margin, net, modes[-1], spec[3], low)

    def predict(self, image, prior):
        raw = gray(image)
        box = spectrum.geometry(raw)
        if box is None:
            return prior
        region = spectrum.enclosure(raw.shape, box, self.margin)
        if region is None:
            return prior
        field = self.detector(spectrum.texture(raw)[None])[0]
        amount, rest = spectrum.evidence(field, self.length, self.radius)
        shortage = amount < self.minimum[0] and rest < self.minimum[1] / 2
        if prior.sum() > region.sum() / 2 or (shortage and not prior.any()):
            prior = region
        if shortage or (prior.any() and not np.array_equal(prior, region)):
            return prior
        batch = self.resize(image)[None]
        points = mobile.scan(self.calibration[0], batch, 6)
        n = int((points[0, :, 2] > self.calibration[2]["threshold"]).sum())
        if n not in (self.count - 1, self.count):
            return prior
        (limit, cutoff, maximum), evaluate = self.verifier
        (fragment, penalty, distance), centers, diffs, worst = next(
            evaluate(batch, points)
        )
        if n == self.count and penalty > cutoff and distance <= maximum:
            return region
        if not prior.any() or (n < self.count and fragment <= limit):
            return prior
        j = self.count if n < self.count else worst
        _, difference = recheck.masks(
            batch.shape[1:], prior.shape, centers[j], diffs[j]
        )
        return difference
