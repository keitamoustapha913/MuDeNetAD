"""Learn narrow, curved foreign material from synthetic occlusions on good images."""

import cv2 as cv
import numpy as np

from .discontinuity import SurfaceNet


def filament(crop, rng):
    n = len(crop)
    # A bent path with a random direction, period and phase, including straight segments.
    t = np.arange(-rng.integers(10, n), rng.integers(10, n), dtype="f")
    a = rng.uniform(-np.pi, np.pi)
    s, c = np.sin(a), np.cos(a)
    center = rng.uniform(0.25, 0.75, 2) * n
    bend = rng.uniform(1, 12) if rng.random() < 0.6 else 0
    v = bend * np.sin(t * rng.uniform(0.05, 0.45) + rng.uniform(-np.pi, np.pi))
    points = np.stack((c * t - s * v, s * t + c * v), 1) + center
    line = np.zeros((n, n), "f")
    cv.polylines(line, [np.rint(points).astype(np.int32)], False, 1, 1)
    dist = cv.distanceTransform(np.uint8(line == 0), cv.DIST_L2, 5)
    radius = rng.uniform(0.65, 3.8)
    alpha = np.clip(radius + 0.5 - dist, 0, 1)
    # A thin highlight on a darker cylinder and a displaced soft shadow.
    dx, dy = rng.integers(-3, 4, 2)
    shadow = cv.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (n, n))
    shade = 1 - cv.GaussianBlur(shadow, (7, 7), 1.4) * rng.uniform(0, 0.65)
    background = crop * shade[..., None]
    color = rng.uniform(15, 240) + rng.normal(0, 12, 3)
    shine = rng.uniform(0, 130) * np.exp(-2 * (dist / radius) ** 2)
    material = (color + shine[..., None]).clip(0, 255)
    sigma = rng.uniform(0.4, 1.3)
    delta = cv.GaussianBlur(
        ((material - background) * alpha[..., None]).astype("f"), (7, 7), sigma
    )
    return np.uint8((background + delta).clip(0, 255)), alpha


def proposal(net, image):
    raw = net.raw(image)
    field = cv.resize(raw, image.shape[1::-1])
    return strongest(field)


class Filament:
    @classmethod
    def learn(cls, train, val, seed):
        obj = cls()
        obj.net = SurfaceNet.learn(train, seed, steps=1100, damage=filament)
        obj.limit = max(proposal(obj.net, im)[0] for im in val)
        return obj

    def propose(self, image):
        return proposal(self.net, image)

    def predict(self, image):
        value, mask = self.propose(image)
        return mask if value > self.limit else np.zeros_like(mask)


def strongest(field):
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    counts = np.bincount(labels.ravel(), weights=field.clip(0).ravel())
    counts[0] = 0
    i = counts.argmax()
    return float(counts[i]), (labels == i) & (i != 0)


class SpatialFilament(Filament):
    @classmethod
    def learn(cls, train, val, seed):
        obj = cls()
        obj.net = SurfaceNet.learn(train, seed, steps=1100, damage=filament)
        # Repeated high responses in a neighborhood suggest a normal edge.
        fields = iter(train)
        first = obj.net.raw(next(fields))
        kernel = np.ones((7, 7), np.uint8)
        response = np.empty((len(train), *first.shape), np.float32)
        response[0] = cv.dilate(first, kernel)
        for i, im in enumerate(fields, 1):
            response[i] = cv.dilate(obj.net.raw(im), kernel)
        obj.background = (
            np.percentile(response, 95, axis=0, overwrite_input=True)
            .clip(0)
            .astype("f")
        )
        obj.limit = max(obj.propose(im)[0] for im in val)
        return obj

    def propose(self, im):
        return strongest(cv.resize(self.net.raw(im) - self.background, im.shape[1::-1]))


def agree(first, second):
    if not (first & second).any():
        return np.zeros_like(first)
    return first | second


def supported(proposals, limits, *, extend=False):
    (a, first), (b, second) = proposals
    if not (first & second).any() or (a <= limits[0] and b <= limits[1]):
        return np.zeros_like(first)
    if extend or (a > limits[0] and b > limits[1]):
        return first | second
    return first if a > limits[0] else second


def confident(scores, areas, limits, overlap):
    # SurfaceNet trains with positive weight 5. Counter the corresponding
    # logit offset when testing mean evidence inside each proposed region.
    return (
        overlap > 0
        and any(s > limit for s, limit in zip(scores, limits, strict=True))
        and all(s > np.log(5.0) * area for s, area in zip(scores, areas, strict=True))
    )


class FilamentInspector:
    def __init__(self, prior, models):
        self.prior = prior
        self.route = prior.route
        self.models = models

    @classmethod
    def learn(cls, train, val, seed, *, starts=(42, 7)):
        from .open_core import CoreInspector

        if len(starts) != 2 or starts[0] == starts[1]:
            raise ValueError("Two distinct starts required")
        prior = CoreInspector.learn(train, val, seed)
        return cls(prior, [SpatialFilament.learn(train, val, s) for s in starts])

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any():
            return prior
        scores, masks = zip(*(m.propose(image) for m in self.models), strict=True)
        if confident(
            scores,
            [m.sum() for m in masks],
            [m.limit for m in self.models],
            (masks[0] & masks[1]).sum(),
        ):
            return masks[0] | masks[1]
        return prior
