"""Find a missing or displaced pattern within a predictive landmark."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

from .conflict_pixels import ordered
from .context_views import observe


def sample(image, row, field, role):
    points = ordered(field.centers, row[:-1, :2])
    r = field.radius
    center = points[role]
    part = cv.getRectSubPix(image, (2 * r, 2 * r), tuple(np.float32(center) - 0.5))
    hist = observe(image, points, r)[1]
    return center, part, int(cdist(hist[None], field.modes).argmin()), hist


def footprint(mean):
    # Estimate the printing surface by interpolating between opposite sides.
    n = len(mean)
    edge = max(1, n // 12)
    z = mean.astype("f")
    weight = np.linspace(0, 1, n, dtype="f")[None, :, None]
    horizontal = (
        z[:, :edge].mean(1, keepdims=True) * (1 - weight)
        + z[:, -edge:].mean(1, keepdims=True) * weight
    )
    vertical = z[:edge].mean(0, keepdims=True) * (1 - weight.transpose(1, 0, 2)) + z[
        -edge:
    ].mean(0, keepdims=True) * weight.transpose(1, 0, 2)
    diff = np.linalg.norm(z - (horizontal + vertical) / 2, axis=2)
    mask = cv.threshold(np.uint8(diff.clip(0, 255)), 0, 1, cv.THRESH_OTSU)[1]
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((edge, edge), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(mask, contours, -1, 1, -1)
    return mask.astype(bool)


def put(mask, shape, point):
    x, y = np.int32(point) - len(mask) // 2
    return (
        cv.warpAffine(
            np.uint8(mask),
            np.float32([[1, 0, x], [0, 1, y]]),
            shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        > 0
    )


@dataclass
class InnerPattern:
    templates: list
    masks: list
    distance: float
    quality: float
    variation: float
    visibility: float = 0.0

    @classmethod
    def learn(cls, model, train, val, rows):
        def samples(images, key):
            return [
                sample(im, row, model.field, model.role)
                for im, row in zip(images, rows[key], strict=True)
            ]

        examples = samples(train, "train")
        r = model.field.radius
        h = r // 2
        if h < 3:
            return None
        means = [
            np.uint8(np.mean([p for _, p, k, _ in examples if k == i], 0))[
                r - h : r + h, r - h : r + h
            ]
            for i in range(len(model.field.modes))
        ]
        templates = [cv.cvtColor(m, cv.COLOR_BGR2GRAY) for m in means]
        model_local = cls(templates, [footprint(m) for m in means], 0.0, 0.0, 0.0)
        scores = []
        for _, patch, kind, _ in examples + samples(val, "val"):
            found, offset, quality, variation = model_local.match(patch)
            if found != kind:
                return None
            scores.append([np.linalg.norm(offset), quality, variation])
        a = np.array(scores)
        model_local.distance = float(a[:, 0].max())
        model_local.quality = float(a[:, 1].min())
        model_local.variation = float(a[:, 2].min())
        peaks = np.concatenate([rows[key][:, -2:, 2] for key in ("train", "val")])
        low, high = peaks[:, 0].min(), peaks[:, 1].max()
        if low <= high:
            return None
        model_local.visibility = float((low + high) / 2)
        return model_local

    def match(self, patch):
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        scores = np.stack(
            [cv.matchTemplate(gray, t, cv.TM_CCOEFF_NORMED) for t in self.templates]
        )
        k, y, x = np.unravel_index(scores.argmax(), scores.shape)
        start = (len(gray) - len(self.templates[0])) // 2
        middle = gray[
            start : start + len(self.templates[0]),
            start : start + len(self.templates[0]),
        ]
        return k, np.array([x, y]) - start, float(scores.max()), float(middle.std())

    def proposals(self, model, image, row, earlier):
        masks = self.candidates(model, image, row, earlier)
        if "both" in masks and (row[:-1, 2] >= self.visibility).all():
            masks["visible"] = masks["both"]
        return masks

    def candidates(self, model, image, row, earlier):
        center, patch, expected, hist = sample(image, row, model.field, model.role)
        if not model.context.accepts(hist):
            return {}
        kind, offset, quality, variation = self.match(patch)
        shape = image.shape[:2]
        if "paired" in earlier:
            if kind == expected:
                return {}
            region = earlier["surroundings"] | put(
                self.masks[kind], shape, center + offset
            )
            return {"pattern": region, "located": region, "both": region}
        typical = put(self.masks[expected], shape, center)
        if variation < self.variation / 2:
            return {"located": typical, "both": typical}
        if (
            kind != expected
            or quality < self.quality * 0.9
            or np.linalg.norm(offset) <= self.distance
        ):
            return {}
        actual = put(self.masks[kind], shape, center + offset)
        return {"located": actual, "both": typical | actual}
