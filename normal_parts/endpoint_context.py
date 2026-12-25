"""Recover weak landmarks from high-confidence shafts and normal tip appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .attachment_end import measurements, project, sample, segments


@dataclass
class Core:
    net: object

    def raw(self, image):
        return self.net.raw(image) - 2


def view(gray, p, q, radius):
    axis = (q - p) / np.linalg.norm(q - p)
    return sample(
        gray, p, axis, np.arange(-5, 32) * radius / 20, np.arange(-14, 15) * radius / 20
    )


def similarity(tile, template):
    return cv.matchTemplate(tile.astype("f"), template, cv.TM_CCOEFF_NORMED).item()


@dataclass
class EndpointContext:
    attachment: object
    template: np.ndarray
    offset: float
    typical: float
    minimum: float

    @classmethod
    def learn(cls, attachment, val):
        if attachment is None:
            return None
        radius = attachment.radius
        tips = []
        offsets = []
        scores = []
        for image in val:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            points, confidence = attachment.detector.locate(image)
            scores.append(confidence[1])
            for x, y in segments(image, Core(attachment.net), radius):
                distance = np.linalg.norm(
                    np.stack([x, y])[:, None] - points[None, :2, :2], axis=2
                )
                if distance.min() > 1.75 * radius:
                    continue
                j, k = np.unravel_index(distance.argmin(), distance.shape)
                if j:
                    x, y = y, x
                p, q, *_ = measurements(gray, x, y, radius)
                tips.append(view(gray, q, p, radius))
                offsets.append((points[k, :2] - x) @ ((x - y) / np.linalg.norm(x - y)))
        if len(tips) < 16:
            return None
        template = np.median(tips, axis=0).astype("f")
        normal = [similarity(tile, template) for tile in tips]
        return cls(
            attachment,
            template,
            float(np.median(offsets)),
            float(np.quantile(normal, 0.1)),
            float(min(scores)),
        )

    def masks(self, image):
        model = self.attachment
        radius = model.radius
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        points, confidence = model.detector.locate(image)
        blank = np.zeros_like(gray, dtype=bool)
        result = dict.fromkeys(("width", "template", "context", "confident"), blank)
        if confidence[1] > model.limit or confidence[0] <= self.minimum:
            return result
        candidates = []
        for x, y in segments(image, Core(model.net), radius):
            if (
                min(
                    np.linalg.norm(x - points[0, :2]), np.linalg.norm(y - points[0, :2])
                )
                < 1.5 * radius
            ):
                continue
            p, q, contrast, left, right = measurements(gray, x, y, radius)
            if (
                contrast >= model.end.contrast
                or left == right
                or max(left, right) < model.end.min_width
            ):
                continue
            if (left - right) * model.end.direction < 0:
                x, y, p, q = y, x, q, p
            candidates.append((contrast, x, y, p, q))
        if not candidates:
            return result
        _, x, y, p, q = min(candidates, key=lambda row: row[0])
        size = model.end.size
        result["width"] = project(gray.shape, p, q, radius, size)
        a, b = [
            similarity(view(gray, u, v, radius), self.template)
            for u, v in [(p, q), (q, p)]
        ]
        if a > b:
            x, y, p, q = y, x, q, p
        start = x + (x - y) / np.linalg.norm(x - y) * (
            self.offset - radius * size[0] / 2
        )
        result["template"] = project(gray.shape, start, q, radius, size)
        result["context"] = (
            result["template"] if min(a, b) < self.typical else result["width"]
        )
        if confidence[1] < self.minimum:
            result["confident"] = result["context"]
        return result

    def refine(self, image, prior, logical):
        """Keep independent surface evidence when a weak landmark disagrees."""
        masks = self.masks(image)
        if use_endpoint(prior.any(), logical.any(), masks["confident"].any()):
            return masks["context"]
        return prior


def use_endpoint(marked, logical, confident):
    return not marked or (logical and confident)
