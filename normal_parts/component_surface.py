"""Learn surface damage in the coordinate frame of each discovered object."""

import cv2 as cv
import numpy as np

from .discontinuity import SurfaceNet


def crease(crop, rng):
    """Simulate a curved cut with irregular edges, shading and color variation."""
    n = len(crop)
    angle = rng.uniform(0, np.pi)
    y, x = np.mgrid[:n, :n] - rng.integers(n // 4, n * 3 // 4, (2, 1, 1))
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    length = rng.uniform(7, 25)
    width = rng.uniform(1, min(11, length))
    noise = cv.resize(rng.standard_normal((12, 12)).astype("f"), (n, n))
    off = v + rng.uniform(-0.45, 0.45) * u * u / length + noise * rng.uniform(0.1, 2)
    d = np.hypot(u / length, off / width)
    mask = cv.GaussianBlur(np.float32(d < 1), (5, 5), rng.uniform(0.4, 1.3))
    value = rng.uniform(20, 105) * np.tanh(
        (off + rng.uniform(-1, 1) * width) / rng.uniform(0.7, 4)
    )
    if rng.random() < 0.5:
        value = -value
    value += rng.normal(0, 20) + noise * rng.uniform(2, 18)
    color = rng.normal(0, 22, size=3)
    z = crop.astype("f") + (value[..., None] + color) * mask[..., None]
    return np.uint8(z.clip(0, 255)), mask


class ComponentSurface:
    radius = np.uint8(np.hypot(*np.mgrid[-64:64, -64:64]) * 2.5)
    interior = np.hypot(*np.mgrid[-32:32, -32:32]) <= 0.88 * 32

    def __init__(self, classes):
        self.classes = classes

    def crop(self, image, row, kind):
        x, y, r = row
        s = 64 / r
        patch = cv.warpAffine(
            image, np.float32([[s, 0, 64 - s * x], [0, s, 64 - s * y]]), (128, 128)
        )
        identity = np.full_like(
            self.radius, round(int(kind) * 255 / (self.classes - 1))
        )
        return np.dstack([patch, self.radius, identity])

    @classmethod
    def learn(cls, samples, types, seed):
        obj = cls(int(types.max()) + 1)
        crops = np.stack(
            [
                obj.crop(im, row, kind)
                for (im, rows), kinds in zip(samples, types)
                for row, kind in zip(rows, kinds)
            ]
        )
        obj.model = SurfaceNet.learn(
            crops, seed, steps=1500, damage=crease, clean_every=4
        )
        return obj

    def fields(self, image, rows, types):
        for row, kind in zip(rows, types):
            raw = self.model.raw(self.crop(image, row, kind))
            yield row, kind, np.where(self.interior, cv.blur(raw, (7, 7)), -np.inf)

    def calibrate(self, observations):
        peaks = [[] for _ in range(self.classes)]
        for _, kind, values in observations:
            peaks[kind].append(values.max())
        self.limits = [max(p, default=np.inf) for p in peaks]

    def project(self, observations, shape):
        result = np.zeros(shape, np.uint8)
        for (x, y, r), kind, values in observations:
            limit = self.limits[kind]
            if values.max() <= limit:
                continue
            _, labels = cv.connectedComponents(np.uint8(values > limit - 2))
            mask = np.isin(labels, np.unique(labels[values > limit]))
            transform = np.float32([[r / 32, 0, x - r], [0, r / 32, y - r]])
            result |= cv.warpAffine(
                np.uint8(mask), transform, shape[::-1], flags=cv.INTER_NEAREST
            )
        return result.astype(np.float32)
