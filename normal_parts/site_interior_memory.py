"""Compare patches at similar distances from recurring object centers."""

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree


def centers(small, cell, count, radius):
    side = int(radius * 1.5)
    y, x = np.mgrid[-side : side + 1, -side : side + 1]
    kernel = np.exp(-(((np.hypot(x, y) / radius - 1) / 0.13) ** 2))

    def votes(channel):
        a, b = [cv.Sobel(channel.astype("f"), cv.CV_32F, i, 1 - i) for i in (1, 0)]
        mag = np.hypot(a, b) + 40
        return sum(
            cv.filter2D(v / mag, cv.CV_32F, (k / radius * kernel).astype("f"))
            for v, k in [(a, x), (b, y)]
        )

    # A bright, less saturated exterior reinforces the boundary vote.
    score = votes(cv.cvtColor(small, cv.COLOR_BGR2GRAY)) - votes(
        cv.cvtColor(small, cv.COLOR_BGR2HSV)[:, :, 1]
    )
    score[~cell] = -np.inf
    result = []
    for _ in range(count):
        _, strength, _, (u, v) = cv.minMaxLoc(score)
        if not np.isfinite(strength):
            return None
        result.append((u, v, strength))
        cv.circle(score, (u, v), round(1.55 * radius), -np.inf, -1)
    return result


def describe(small, points, radius, roi):
    color = small.astype("f")
    b, g, r = cv.split(color)
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    y, x = np.indices(gray.shape)
    distance = (
        np.minimum.reduce([np.hypot(y - v, x - u) for u, v, _ in points]) / radius
    )
    values = [gray / 30, (r - g) / 16, (g - b) / 16]
    for k in (3, 7):
        values.append(cv.blur(abs(gray - cv.blur(gray, (k, k))), (5, 5)) / 4)
    return np.dstack([cv.blur(np.dstack(values), (3, 3)), distance.clip(0.6, 1.6) * 3])[
        roi
    ]


def strongest(field, threshold=0.8):
    n, labels = cv.connectedComponents(np.uint8(field > threshold))
    if n < 2:
        return 0, None
    scores = np.bincount(labels.ravel(), weights=(field - threshold).clip(0).ravel())
    index = np.argmax(scores[1:]) + 1
    return scores[index], labels == index


def review(images, cell, count, radius):
    train, val, test = images
    side = 2 * round(radius * 0.28) + 1
    roi = cv.dilate(cell.astype("B"), np.ones((side, side), "B")) > 0

    def observe(image):
        small = cv.resize(image, cell.shape[::-1], interpolation=cv.INTER_AREA)
        pts = centers(small, cell, count, radius)
        if pts is None:
            return None
        return pts[-1][2], describe(small, pts, radius, roi)

    bank = [
        result[1][::5] for image in train[::4] if (result := observe(image)) is not None
    ]
    if not bank:
        return {}
    memory = cKDTree(np.vstack(bank))

    def candidate(image, minimum=-np.inf):
        observation = observe(image)
        if observation is None or observation[0] < minimum:
            return None
        strength, data = observation
        field = np.zeros(cell.shape, "f")
        field[roi] = memory.query(data, eps=0.35)[0]
        score, mask = strongest(cv.blur(field, (5, 5)))
        return strength, score, mask

    held = [candidate(im) for im in val]
    if not held or any(row is None for row in held):
        return {}
    floor = np.percentile([row[0] for row in held], 5)
    limit = max(row[1] for row in held)
    changes = {}
    for i, im in enumerate(test):
        row = candidate(im, floor)
        if row is not None and row[1] > limit:
            changes[i] = cv.dilate(row[2].astype("B"), np.ones((5, 5), "B")) > 0
    return changes
