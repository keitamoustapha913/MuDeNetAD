"""Learn small surface defects by comparing aligned components with normal views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .discontinuity import SurfaceNet
from .endpoint_surface import transform


def view(im, b, i):
    v, u = np.mgrid[-0.125:1.125:80j, -0.125:1.125:80j]
    return cv.remap(im, transform(b, i, np.stack([u, v], 2)), None, cv.INTER_LINEAR)


def damage(im, rng):
    """Apply local displacement or color corruption and weight the visible change."""
    n = len(im)
    alpha = np.zeros((n, n), "f")
    center = tuple(rng.integers(6, n - 6, size=2).tolist())
    length = int(rng.integers(6, 19))
    cv.ellipse(
        alpha,
        center,
        (length, int(rng.integers(3, length + 1))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    alpha = cv.GaussianBlur(alpha, (9, 9), rng.uniform(0.4, 2))
    mode = rng.integers(5)
    if mode < 3:
        shift = rng.integers(-24, 25, size=2)
        altered = np.roll(im, shift, (0, 1))
    elif mode == 3:
        altered = rng.uniform(0, 255, size=3)
    else:
        altered = np.clip(
            im.astype("f") + rng.uniform(50, 150) * rng.choice([-1, 1]), 0, 255
        )
    diff = altered - im.astype("f")
    return np.uint8(im + alpha[..., None] * diff), alpha * np.minimum(
        1, np.max(abs(diff), axis=2) / 45
    )


def project(mask, b, i, shape):
    corners = transform(
        b, i, np.array([[-0.125, -0.125], [1.125, -0.125], [-0.125, 1.125]])
    )
    mat = cv.getAffineTransform(np.float32([[0, 0], [79, 0], [0, 79]]), corners)
    return cv.warpAffine(cv.resize(mask.astype("f"), (80, 80)), mat, shape[::-1]) > 0.5


def align(im, b, i, ref, size):
    box = b.copy()
    box[2:4] = size
    # Robust global registration via local search in the normal coordinate system.
    v, u = (np.mgrid[-16:96, -16:96] / 79) * 1.25 - 0.125
    g = transform(box, i, np.stack([u, v], 2))
    patch = cv.remap(im, g, None, cv.INTER_LINEAR)
    cost = cv.matchTemplate(patch, ref[10:-10, 10:-10], cv.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(cost.argmax(), cost.shape)
    box[:2] += g[30 + y, 30 + x] - g[56, 56]
    return box


@dataclass
class ComponentDamage:
    heights: np.ndarray
    references: np.ndarray
    width: float
    tolerance: float
    net: SurfaceNet | None = None
    limit: float = 0.0

    def sample(self, im, b, i):
        index = abs(self.heights - b[3]).argmin()
        ref = self.references[index]
        size = (self.width, self.heights[index])
        if max(abs(b[2:4] - size)) > self.tolerance:
            b = align(im, b, i, ref, size)
        return b, np.concatenate([view(im, b, i), ref], 2)

    @classmethod
    def learn(cls, surface, train, validation, seed):
        if surface is None:
            return None

        def observations(images):
            for im in images:
                boxes = surface.boxes(im)
                if len(boxes) != 2:
                    continue
                frame = np.rot90(im) if surface.vertical else im
                for i, b in enumerate(boxes):
                    yield frame, b, i

        fit = list(observations(train))
        check = list(observations(validation))
        if len(fit) < max(16, 1.9 * len(train)) or len(check) < max(
            8, 1.9 * len(validation)
        ):
            return None
        boxes = np.stack([b for _, b, _ in fit])
        kinds = abs(boxes[:, 3, None] - surface.heights).argmin(1)
        if np.bincount(kinds, minlength=len(surface.heights)).min() < 8:
            return None
        views = np.stack([view(*row) for row in fit])
        refs = np.array(
            [views[kinds == j].mean(0) for j in range(len(surface.heights))], "uint8"
        )
        widths = np.array([b[2] for _, b, _ in fit + check])
        width = np.median(widths)
        tolerance = np.ceil(np.quantile(abs(boxes[:, 2] - width), 0.99))
        model = cls(surface.heights, refs, width, tolerance)
        samples = np.stack([model.sample(*row)[1] for row in fit + check])
        with torch.random.fork_rng(devices=[]):
            model.net = SurfaceNet.learn(
                samples[: len(fit)], seed, steps=700, damage=damage
            )
        # Require a strong neighborhood response, even on a very clean reference set.
        peaks = [model.peak(model.net.raw(x)) for x in samples]
        model.limit = max(2.7, float(np.quantile(peaks, 0.999)))
        return model

    @staticmethod
    def peak(values):
        return cv.blur(values, (3, 3)).max()

    def predict(self, surface, image):
        boxes = surface.boxes(image)
        if len(boxes) != 2:
            return None
        frame = np.rot90(image) if surface.vertical else image
        mask = np.zeros(frame.shape[:2], bool)
        for i, b in enumerate(boxes):
            box, sample = self.sample(frame, b, i)
            values = self.net.raw(sample)
            if self.peak(values) <= self.limit:
                continue
            _, labels = cv.connectedComponents(np.uint8(values > 1.5))
            selected = np.isin(labels, np.unique(labels[values > self.limit]))
            mask |= project(selected, box, i, frame.shape[:2])
        if not mask.any():
            return None
        return np.rot90(mask, -1) if surface.vertical else mask
