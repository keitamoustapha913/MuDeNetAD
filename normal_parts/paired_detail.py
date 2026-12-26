"""Measure whether a displaced occurrence of a local pattern is unusual."""

import cv2 as cv
import numpy as np


def planes(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    blur = cv.GaussianBlur(gray, (0, 0), 1.2)
    dx = cv.Sobel(blur, -1, 1, 0)
    dy = cv.Sobel(blur, -1, 0, 1)
    mag = cv.magnitude(dx, dy)
    scale = np.sqrt(1 + cv.blur(mag**2, (13, 13)))
    return np.dstack((dx / scale, dy / scale, mag / scale))


def proposals(image, prior, limit=0.15):
    x, y, w, h = cv.boundingRect(np.uint8(prior))
    size = round(np.sqrt(prior.sum()))
    if size < 6 or max(w, h) > 3 * size:
        return
    d = 2 * size
    a, b = max(0, x - d), max(0, y - d)
    box = np.s_[b : y + h + d, a : x + w + d]
    field = planes(image[box])
    tile = field[y - b : y - b + h, x - a : x - a + w]
    part = np.uint8(prior[y : y + h, x : x + w])
    for turn in (False, True):
        pattern = tile
        active = part
        if turn:
            pattern = tile[::-1, ::-1] * np.float32([-1, -1, 1])
            active = part[::-1, ::-1].copy()
        overlap = cv.matchTemplate(
            np.float32(prior[box]), np.float32(active), cv.TM_CCORR
        )
        for channel in (2, 3):
            values = cv.matchTemplate(
                field[..., :channel],
                pattern[..., :channel],
                cv.TM_CCORR_NORMED,
                mask=active,
            )
            values[(overlap > prior.sum() * limit) | ~np.isfinite(values)] = -1
            _, value, _, (u, v) = cv.minMaxLoc(values)
            if value <= 0:
                continue
            other = np.zeros_like(prior)
            other[b + v : b + v + h, a + u : a + u + w] = active
            distance = np.hypot(a + u - x, b + v - y) / size
            yield f"{int(turn)}_{channel}", value, float(distance), other


def reference(image, mask, normal):
    """Measure how often normal images contain the same edge arrangement."""
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    tile = planes(image)[y : y + h, x : x + w]
    part = np.uint8(mask[y : y + h, x : x + w])
    result = []
    for field in normal:
        best = []
        for turn in (False, True):
            pattern = tile if not turn else tile[::-1, ::-1] * np.float32([-1, -1, 1])
            support = part if not turn else part[::-1, ::-1].copy()
            values = cv.matchTemplate(field, pattern, cv.TM_CCORR_NORMED, mask=support)
            best.append(float(np.max(values[np.isfinite(values)], initial=0)))
        result.append(max(best))
    return result


def accepted(match, free, refs):
    return match >= 0.9 * free and match > np.median(refs)


def complete(image, prior, normal):
    if not prior.any():
        return prior
    option = next((v for v in proposals(image, prior) if v[0] == "1_3"), None)
    if option is None:
        return prior
    _, value, _, other = option
    if not (other & prior).any():
        return prior
    free = next(p for name, p, _, _ in proposals(image, prior, 1.01) if name == "1_3")
    if value < 0.9 * free:
        return prior
    if accepted(value, free, reference(image, prior, normal)):
        return prior | other
    return prior


def bank(train):
    # Bound the comparisons even if the number of training images changes.
    return [planes(im) for im in train[:: max(1, (len(train) + 23) // 24)]]


class DetailInspector:
    def __init__(self, prior, inventory, normal):
        self.prior = prior
        self.inventory = inventory
        self.route = prior.route
        self.normal = normal

    @classmethod
    def learn(cls, train, val, seed):
        from .edge_teacher import EdgeInspector
        from .spatial_tip import find_stage
        from .variable_lines import LineInspector

        prior = LineInspector.learn(train, val, seed)
        stage = find_stage(prior, EdgeInspector) if prior.route == "mobile" else None
        inventory = None if stage is None else stage.inventory
        return cls(prior, inventory, bank(train) if inventory is not None else [])

    def predict(self, image):
        prior = self.prior.predict(image)
        if not self.normal or not prior.any() or self.inventory.predict(image).any():
            return prior
        return complete(image, prior, self.normal)
