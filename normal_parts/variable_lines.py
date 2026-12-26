"""Find long, unusually smooth lines inside automatically located variable material."""

import cv2 as cv
import numpy as np
import torch

from .mobile_profile import MobileProfile, candidates, fit


def envelope(train):
    values = np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train])
    spread = values.std(0).astype("f")
    radius = round(min(spread.shape) / 40)
    blurred = cv.blur(spread, (2 * radius + 1,) * 2)
    mask = np.uint8(blurred > np.percentile(spread, 65))
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    return cv.boundingRect(np.uint8(labels == (1 + stats[1:, 4].argmax())))


def learn_many(train, val, seeds, *, whole=False):
    box = (0, 0, *train.shape[1:3][::-1]) if whole else envelope(train)
    if box is None:
        return {}
    detector = cv.createLineSegmentDetector()
    descriptors = np.float32(
        [r[0] for image in train for r in candidates(image, box, detector)]
    )
    models = {}
    for s in seeds:
        with torch.random.fork_rng(devices=[]):
            learned = fit(descriptors, int(s))
        if learned is None:
            continue
        model = MobileProfile()
        model.box = box
        model.detector = detector
        model.net, model.mean, model.std = learned
        model.limit = max(0.0, max(model.response(im)[0] for im in val))
        models[s] = model
    return models


def expand(image, prior, ridge, fraction):
    """Continue a smooth ridge until the median cross section returns to background."""
    pts = np.column_stack(np.nonzero(ridge)[::-1])
    if len(pts) < 2:
        return prior
    center = pts.mean(0)
    axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    normal = np.array([-axis[1], axis[0]])
    radius = int(np.ceil(abs((pts - center) @ normal).max()))
    extent = int(np.floor(abs((pts - center) @ axis).max())) - radius
    if extent < radius or radius < 1:
        return prior
    u, v = np.meshgrid(
        np.arange(-extent, extent + 1), np.arange(-4 * radius, 4 * radius + 1)
    )
    coords = np.float32(center + u[..., None] * axis + v[..., None] * normal)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    profile = np.median(
        cv.remap(gray, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT),
        axis=1,
    )
    peak = profile[3 * radius : 5 * radius + 1].argmax() + 3 * radius
    floor = np.percentile(profile, 10)
    threshold = floor + fraction * (profile[peak] - floor)
    lo = hi = peak
    while lo > 0 and profile[lo - 1] > threshold:
        lo -= 1
    while hi < len(profile) - 1 and profile[hi + 1] > threshold:
        hi += 1
    if not lo or hi == len(profile) - 1:
        return prior
    corners = np.rint(coords[[lo, lo, hi, hi], [0, -1, -1, 0]]).astype(np.int32)
    return cv.fillPoly(np.uint8(prior | ridge), [corners], 1) > 0


def gaps(prior, ridge):
    """Count consecutive cross sections without support from the incoming mask."""
    pts = np.column_stack(np.nonzero(ridge)[::-1])
    axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    position = pts @ axis
    count, edges = np.histogram(position, bins=16)
    shared = np.histogram(position[prior[ridge]], bins=edges)[0]
    indices = np.flatnonzero(np.r_[True, (shared > 0) | (count == 0), True])
    return int(np.diff(indices).max() - 1)


def extend(model, image, prior):
    if model is None or not prior.any():
        return prior
    ridge = model.predict(image)
    if ridge is None or not (ridge & prior).any():
        return prior
    grown = expand(image, prior, ridge, 0.01)
    if (grown & ~prior).sum() > 2 * (ridge & ~prior).sum():
        return prior
    return grown


class LineInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model
        self.route = prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .radial_profile import RadialInspector

        prior = RadialInspector.learn(train, val, seed)
        usable = prior.route == "mobile" and prior.prior.inventory is not None
        return cls(prior, learn_many(train, val, [seed]).get(seed) if usable else None)

    def predict(self, image):
        prior = self.prior.predict(image)
        if (
            self.model is None
            or not prior.any()
            or self.prior.prior.inventory.predict(image).any()
        ):
            return prior
        return extend(self.model, image, prior)
