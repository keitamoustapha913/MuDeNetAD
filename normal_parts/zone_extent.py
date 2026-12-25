"""Learn the complete extent of an insertion from incomplete appearance evidence."""

import cv2 as cv
import numpy as np
import torch

from .zone_refinement import stain, train
from .zone_surface import components, windows


def example(row, rng, mode):
    (im, bg, mask, center), images = row
    if mode >= 12:
        result, target = stain(row[0], rng, mode)
        op = cv.erode if rng.random() < 0.5 else cv.dilate
        size = int(rng.integers(1, 5))
        rough = op(np.uint8(target * 255), np.ones((size, size), "uint8"))
        return np.dstack([result, rough, cv.absdiff(result, bg).max(2)]), target
    if mode < 6:
        target = mask.astype("f")
        source = im.copy()
        core = mask & (cv.absdiff(im, bg).max(2) > 150)
        if mode != 0:
            color = rng.uniform(0, 255, 3)
            if mode == 1:
                color *= 0.2
            alpha = cv.GaussianBlur(core.astype("f"), (5, 5), 0.8)[..., None]
            source = np.uint8(
                im * (1 - alpha)
                + alpha * color * (0.6 + 0.4 * im.max(2)[..., None] / 255)
            )
        seed = core.astype("uint8")
        target = cv.dilate(target, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    else:
        target = np.zeros(mask.shape, "f")
        rect = (
            (56.0, 56.0),
            tuple(rng.uniform([26, 10], [60, 26])),
            rng.uniform(0, 180),
        )
        cv.fillConvexPoly(target, np.int32(cv.boxPoints(rect)), 1)
        color = np.median(im[mask], 0) if mode < 9 else rng.uniform(20, 215, 3)
        source = np.uint8(
            (color + rng.normal(0, 5 if mode < 9 else 45, (*mask.shape, 1))).clip(
                0, 255
            )
        )
        seed = np.uint8(target)
        center = np.array([56, 56])
    dest, ref, _, _ = images[rng.integers(len(images))]
    shift = rng.uniform(34, 78, 2) - center
    mat = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])

    def move(a):
        return cv.warpAffine(a, mat, (112, 112))

    target = move(target)
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.35, 1.15))[..., None]
    result = np.uint8(dest * (1 - alpha) + move(source) * alpha)
    size = int(rng.integers(1, 7))
    rough = move(seed * 255)
    op = cv.erode if rng.random() < 0.7 else cv.dilate
    rough = op(rough, np.ones((size, size), "uint8"))
    if rng.random() < 0.5:
        cv.circle(
            rough,
            tuple(map(int, rng.integers(25, 87, 2))),
            int(rng.integers(7, 24)),
            0,
            -1,
        )
    return np.dstack([result, rough, cv.absdiff(result, ref).max(2)]), target


class ZoneExtent:
    @classmethod
    def learn(cls, images, boxes, seed):
        self = cls()
        self.regions = windows(boxes, images[0].shape[:2])
        body, _ = components(images[::3], self.regions)
        if len(body) < 16:
            return None
        pixels = np.concatenate([im[m] for im, _, m, _ in body[::3]]).astype("f")
        self.color = np.median(pixels, 0)
        self.radius = 2 * np.median(np.linalg.norm(pixels - self.color, axis=1))
        self.minimum = np.percentile([self.ordinary(im).sum() for im, *_ in body], 5)
        if self.minimum <= 0:
            return None
        self.background = np.uint8(np.median(images[:: max(1, len(images) // 62)], 0))
        self.typical = (
            float(np.median([m.sum() for _, _, m, _ in body]))
            * (self.regions[0][2] / 112) ** 2
        )
        self.net = train(
            [(row, body) for row in body],
            seed,
            steps=550,
            generate=example,
            channels=5,
            batch_size=16,
        )
        return self

    def ordinary(self, image):
        return np.linalg.norm(image.astype("f") - self.color, axis=2) < self.radius

    @torch.no_grad()
    def refine(self, image, mask):
        if mask.sum() < 0.3 * self.typical:
            return mask

        # A local stain can resemble a recolored part. Require evidence for
        # another ordinary component before extending a partial detection.
        def coverage(box):
            x, y, n = box
            return mask[y : y + n, x : x + n].sum()

        x, y, n = max(self.regions, key=coverage)
        region = np.s_[y : y + n, x : x + n]
        remaining = self.ordinary(image[region]) & ~mask[region]
        if remaining.sum() < self.minimum * 0.5:
            return mask
        y, x = np.nonzero(mask)
        n = self.regions[0][2]
        x = int(np.clip(round(x.mean()) - n // 2, 0, image.shape[1] - n))
        y = int(np.clip(round(y.mean()) - n // 2, 0, image.shape[0] - n))
        z = np.s_[y : y + n, x : x + n]
        inp = np.dstack(
            [
                image[z],
                np.uint8(mask[z]) * 255,
                cv.absdiff(image[z], self.background[z]).max(2),
            ]
        )
        tile = cv.resize(inp, (112, 112))
        score = self.net(torch.from_numpy(tile[None]))[0].numpy()
        result = np.zeros_like(mask)
        result[z] = cv.resize(score, (n, n)) > 0
        # Keep the connected prediction best supported by the initial alert.
        count, labels = cv.connectedComponents(np.uint8(result))
        if count < 2:
            return mask
        overlap = np.bincount(labels[mask], minlength=count)
        idx = 1 + np.argmax(overlap[1:])
        return labels == idx if overlap[idx] > 0.5 * mask.sum() else mask
