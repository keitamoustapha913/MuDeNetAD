"""Find recurring parts by their exterior even when the opening is obscured."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import data
from . import site_compact_core as core
from . import site_contrast_inventory as contrast
from .site_color_density import UnseenColor

POLICIES = ("exterior_patch", "opening", "broad_color", "local_color")


def reduced(image):
    return cv.resize(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv.INTER_AREA,
    )


def patches(image, points, side):
    return np.stack(
        [cv.getRectSubPix(image, (side, side), tuple(map(float, p))) for p in points]
    )


def bank(images, pattern, count, side):
    rows, _ = contrast.examples(images, pattern, count)
    return np.stack(
        [
            patches(im, (row[:, 1:] - 0.5) / 2, side)
            for im, row in zip(images, rows, strict=True)
        ]
    )


def match(image, template, opening, n):
    scores = cv.matchTemplate(
        image.astype("f"), template, cv.TM_CCOEFF_NORMED, mask=(~opening).astype("B")
    )
    scores[~np.isfinite(scores)] = -1
    ids = np.argwhere(scores == cv.dilate(scores, np.ones(template.shape, "B")))
    ids = ids[np.argsort(-scores[tuple(ids.T)])[:n]]
    return scores[tuple(ids.T)], ids[:, ::-1] + len(template) // 2


@dataclass
class Reference:
    train: np.ndarray
    validation: np.ndarray
    count: int
    template: np.ndarray
    limit: float
    color: UnseenColor

    @classmethod
    def learn(cls, root):
        normal = data.load_normals(root / "train/good")
        valid = data.load_normals(root / "validation/good")
        train = [reduced(im) for im in normal]
        val = [reduced(im) for im in valid]
        pattern = contrast.discover(train)
        if pattern is None or pattern[-1] <= 0:
            return None
        t, k = pattern[:2]
        side = len(t) + 2 * (len(t) // 4)
        if side > min(train[0].shape):
            return None
        x = bank(train, t, k, side)
        v = bank(val, t, k, side)
        masks = core.interior(x, k)
        if masks is None:
            return None
        template = np.median(x[:, :k], (0, 1)).astype("f")
        surplus = []
        for image in train + val:
            scores, _ = match(image, template, masks[0], k + 1)
            if len(scores) > k:
                surplus.append(scores[k])
        if not surplus:
            return None
        return cls(
            x.astype("f") / 255,
            v.astype("f") / 255,
            k,
            template,
            max(surplus),
            UnseenColor.learn(normal, valid),
        )

    def opening(self, model, image):
        small = reduced(image)
        scores, points = match(small, self.template, model.region, self.count)
        points = points[scores > self.limit]
        if not len(points):
            return None
        side = len(self.template)
        samples = patches(small, points, side).astype("f") / 255
        present, error = model.scores(samples)
        keep = (present > 0) & (error > model.limit)
        if not keep.any():
            return None
        best = np.argmax(np.where(keep, error, -np.inf))
        return core.project(
            image.shape[:2], points[best] * 2 + 0.5, side * 2, model.region.astype("f")
        )

    def inspect(self, paths, areas, seed, *, colors=None):
        model = core.Interior.fit(self.train, self.validation, self.count, seed)
        broad = self.count * (2 * len(self.template)) ** 2
        for i, (path, area) in enumerate(zip(paths, areas, strict=True)):
            image = data.read(path)
            opening = self.opening(model, image) if model is not None else None
            color = self.color.predict(image, np.zeros(image.shape[:2], bool))
            if colors is not None and color.any():
                colors[i] = color
            local = color if color.any() else opening
            yield opening, local if area > broad else opening, local
