"""Confirm excess neural landmarks against normal component appearances."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from .area_landmarks import learn_landmarks
from .materials import compartments


def interiorvec(im, pts, r):
    out = []
    for p in pts:
        a = cv.getRectSubPix(im, (2 * r, 2 * r), tuple(map(float, p[:2])))
        g = cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype("f")
        y, x = np.ogrid[-r:r, -r:r]
        mask = (x * x + y * y) < (0.7 * r) ** 2
        tex = np.stack([abs(g - cv.blur(g, (s, s))) for s in (3, 7, 15)], -1)
        out.append(
            np.percentile(
                np.dstack((a, tex))[mask], [10, 25, 50, 75, 90], axis=0
            ).ravel()
        )
    return np.stack(out)


def locate(det, ims):
    return np.stack([np.column_stack(det.locate(im)) for im in ims])


def envelope(part, pts, radius):
    mask = np.uint8(part)
    for point in pts:
        cv.circle(mask, tuple(np.rint(point[:2]).astype(int)), radius, 1, -1)
    hull = cv.convexHull(cv.findNonZero(mask))
    return cv.fillConvexPoly(mask, hull, 1) > 0


@dataclass
class Crowd:
    detector: object
    part: np.ndarray
    radius: int
    limit: float
    reference: np.ndarray
    scale: np.ndarray
    maximum: float

    @classmethod
    def learn(cls, train, val, seed):
        _, parts = compartments(train)
        if len(parts) < 2:
            return None
        detector = learn_landmarks(train, seed, refine=True)
        if not hasattr(detector, "radius"):
            return None
        t, v = locate(detector, train), locate(detector, val)
        return cls.fit(train, val, parts, detector, t, v)

    @classmethod
    def fit(cls, train, val, parts, detector, t, v):
        radius = round(detector.radius * max(train.shape[1:3]) / 96)
        limit = max(t[:, -1, 2].max(), v[:, -1, 2].max())
        if radius < 2 or limit >= v[:, -2, 2].min():
            return None
        x, y = t[:, :-1, :2].astype(int).transpose(2, 0, 1)
        rates = [part[y, x].mean() for part in parts]
        if max(rates) <= 0.5:
            return None
        part = parts[np.argmax(rates)]

        def matrix(ims, p):
            return np.concatenate(
                [
                    interiorvec(im, pts[:-1], radius)
                    for im, pts in zip(ims, p, strict=True)
                ]
            )

        bank = matrix(train, t)
        scale = bank.std(0).clip(1)
        reference = bank / scale
        maximum = cdist(matrix(val, v) / scale, reference).min(1).max()
        return cls(detector, part, radius, limit, reference, scale, maximum)

    def options(self, im, points):
        if points[-1, 2] <= self.limit:
            return {}
        x, y = points[:, :2].astype(int).T
        if not self.part[y, x].all():
            return {}
        mask = envelope(self.part, points, self.radius)
        result = {"count": mask}
        z = interiorvec(im, points, self.radius)
        if cdist(z / self.scale, self.reference).min(1).max() <= self.maximum:
            result["verified"] = mask
        return result

    def refine(self, im, previous):
        if not 0 < previous.sum() < self.part.sum():
            return previous
        points = np.column_stack(self.detector.locate(im))
        return self.options(im, points).get("verified", previous)
