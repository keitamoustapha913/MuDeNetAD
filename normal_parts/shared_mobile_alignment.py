"""Refine existing tip warnings by fitting aligned healthy appearances."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .shared_mobile_extra import aligned_medians
from .shared_mobile_lengths import ends


def centered(patches):
    """Remove local brightness down each column before comparing silhouettes."""
    delta = patches - patches.mean(-2, keepdims=True)
    return delta / np.linalg.norm(delta, axis=(-1, -2), keepdims=True).clip(0.01)


def patterns(sizes, r, medians):
    # Extrapolate a shorter candidate by repeating the observed length ratio.
    step = max(1, r // 6)
    short = round(sizes[0] ** 2 / sizes[1] / step) * step
    widths = np.r_[short, sizes]
    edge = min(15, round(r * 0.75))
    y, x = np.mgrid[-edge : edge + 1 : step, -edge : sizes[1] + step * 2 : step].astype(
        "f"
    )
    samples = []
    for length, a in zip(widths, [medians[0], *medians], strict=True):
        patch = cv.remap(
            a,
            ((x + r // 2) * 64 / length + 16).astype("f"),
            y + 16,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        patch[:, x[0] > length - r // 2 + 1] = 0
        samples.append(patch)
    return widths, x, y, centered(np.stack(samples))


def search(image, point, heading, x, y, templates, radius):
    shift = round(radius / 3)
    angle, along, side = np.array(
        np.meshgrid(
            np.arange(-9, 10) + heading,
            np.linspace(-shift, shift, 5),
            np.linspace(-shift, shift, 9),
        )
    ).reshape(3, -1)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    origin = point + np.stack([c * along - s * side, s * along + c * side], 1)
    c, s = c[:, None, None], s[:, None, None]
    grid = origin[:, None, None] + np.stack([c * x - s * y, s * x + c * y], -1)
    patches = (
        cv.remap(
            image, grid.reshape(-1, x.shape[1], 2).astype("f"), None, cv.INTER_LINEAR
        )
        .reshape(len(angle), *x.shape)
        .astype("f")
    )
    score = (
        centered(patches).reshape(len(angle), -1)
        @ templates.reshape(len(templates), -1).T
    )
    best = score.argmax(0)
    fixed = np.argmin((angle - heading) ** 2 + along**2 + side**2)
    return np.c_[origin[best], angle[best], score[best, np.arange(len(best))]], score[
        fixed
    ]


@dataclass
class Alignment:
    widths: np.ndarray
    x: np.ndarray
    y: np.ndarray
    templates: np.ndarray
    radius: int

    @classmethod
    def learn(cls, pairs, images, rows):
        medians = aligned_medians(pairs, images, rows)
        return cls(*patterns(pairs.sizes, pairs.radius, medians), pairs.radius)

    def mask(self, shape, points, angles, ids):
        lengths = self.widths[ids]
        direction = np.stack(
            [np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))], 1
        )
        mid = points + direction * (lengths[:, None] / 2 - self.radius // 2)
        pair = np.c_[lengths, np.zeros((2, 2)), mid, angles]
        return ends(
            shape, pair, [False, False], self.widths[1:], round(0.85 * self.radius)
        )

    def predict(self, image, points, angles):
        fits, fixed = map(
            np.stack,
            zip(
                *(
                    search(image, p, a, self.x, self.y, self.templates, self.radius)
                    for p, a in zip(points, angles, strict=True)
                )
            ),
        )
        ids = fits[:, :, 3].argmax(1)
        best = fits[np.arange(len(ids)), ids]
        return self.mask(image.shape, points, angles, fixed.argmax(1)), self.mask(
            image.shape, best[:, :2], best[:, 2], ids
        )


def variants(prior, fixed, aligned):
    return {
        "prior": prior,
        "wider": cv.dilate(prior.astype("B"), np.ones((3, 3), "B")) > 0,
        "fixed": prior | fixed,
        "replace": aligned if (prior & aligned).any() else prior,
        "union": prior | aligned,
    }
