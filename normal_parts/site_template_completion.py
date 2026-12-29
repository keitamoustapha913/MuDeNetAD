"""Refind recurring regions by appearance and test completion of their types."""

import itertools

import cv2 as cv
import numpy as np

from . import site_set_completion as sets
from .object_quantity import best_split


def template(group, train):
    observations = []
    areas = []
    for im in train[::3]:
        small, labels, ids = group.regions(im)
        if len(ids) != group.count:
            continue
        centers = []
        for i in ids:
            y, x = np.where(labels == i)
            areas.append(len(x))
            centers.append((float(x.mean()), float(y.mean())))
        observations.append((small, centers))
    if not areas:
        return None
    radius = min(round(np.sqrt(np.median(areas))), 64)
    if radius < 6:
        return None
    size = (2 * radius + 1,) * 2
    return np.median(
        [cv.getRectSubPix(im, size, p) for im, points in observations for p in points],
        axis=0,
    ).astype("B")


def locate(image, pattern, count):
    small = sets.planes(image)[0]
    r = len(pattern) // 2
    field = cv.matchTemplate(small, pattern, cv.TM_CCOEFF_NORMED)
    rows = []
    for _ in range(count + 1):
        _, score, _, (x, y) = cv.minMaxLoc(field)
        rows.append((x + r, y + r, score))
        cv.circle(field, (x, y), r, -2, -1)
    return np.array(rows)


def cutoff(rows):
    if (rows[:, -1, 2] < -1).any():
        return None
    low = np.percentile(rows[:, -2, 2], 5)
    high = np.percentile(rows[:, -1, 2], 95)
    return (low + high) / 2 if low > high else None


def features(images, points, radius):
    side = 2 * radius + 1
    distance = np.hypot(*(np.indices((side, side)) - radius))
    bands = np.arange(7) * radius / 6
    masks = [(distance >= a) & (distance < b) for a, b in itertools.pairwise(bands)]
    result = []
    for im, row in zip(images, points, strict=True):
        gray = cv.cvtColor(sets.planes(im)[0], cv.COLOR_BGR2GRAY)
        crops = np.stack(
            [cv.getRectSubPix(gray, (side, side), tuple(p[:2])) for p in row[:-1]]
        )
        result.append(
            np.stack(
                [
                    fn(crops[:, mask], axis=1)
                    for mask in masks
                    for fn in (np.mean, np.std)
                ],
                axis=1,
            )
        )
    return np.array(result, "f")


def partition(groups):
    train = groups[0]
    mean = train.mean((0, 1))
    scale = train.std((0, 1)).clip(0.001)
    z = (train - mean) / scale
    split = best_split(z[::2], z[1::2])
    if split is None:
        return None
    _, _, expected, axis, cut = split
    codes = [(((x - mean) / scale @ axis) < cut).astype("f")[..., None] for x in groups]
    if not (codes[1].sum(1) == expected).all():
        return None
    return expected, codes


def alarms(groups, nets):
    train, val, test = groups
    model, (evidence, _, _) = sets.prepare(train)
    held = sets.errors(model, evidence, val, nets)
    scores = sets.errors(model, evidence, test, nets)
    return held.mean((0, 1)), scores.max(1) > held.max((0, 1))


def evaluate(group, images, nets):
    train, val, test = images
    pattern = template(group, train)
    if pattern is None:
        return None

    def scans(ims):
        return np.stack([locate(im, pattern, group.count) for im in ims])

    validation = scans(val)
    limit = cutoff(validation)
    if limit is None:
        return None
    points = [scans(train), validation, scans(test)]
    radius = len(pattern) // 2
    raw = [features(ims, row, radius) for ims, row in zip(images, points, strict=True)]
    result = partition(raw)
    if result is None:
        return None
    expected, codes = result
    errors, flags = alarms(codes, nets)
    _, continuous = alarms(raw, nets)
    direct = codes[2].sum((1, 2)) != expected
    decisions = np.column_stack(
        [
            np.zeros(len(test), bool),
            continuous[:, 5:7],
            flags[:, 0],
            flags[:, 5:7],
            direct,
        ]
    )
    return points, limit, radius, errors, decisions


def enclosure(points, radius, shape):
    region = np.zeros((192, 256), "B")
    hull = cv.convexHull(np.int32(points[:, :-1, :2].reshape(-1, 2)))
    cv.fillConvexPoly(region, hull, 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    region = cv.dilate(region, kernel)

    return cv.resize(region, shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def masks(result, shape):
    points, limit, radius, _, decisions = result

    def resize(a):
        return cv.resize(a, shape[::-1], interpolation=cv.INTER_NEAREST) > 0

    support = enclosure(points[0], radius, shape)
    empty = np.zeros_like(support)
    for row, choices in zip(points[2], decisions, strict=True):
        if row[-1, 2] > limit:
            out = np.zeros((192, 256), "B")
            for x, y, _ in row:
                cv.circle(out, (int(x), int(y)), radius, 1, -1)
            yield [resize(out)] * len(choices)
        elif row[-2, 2] <= limit:
            yield [support] * len(choices)
        else:
            yield [support if alarm else empty for alarm in choices]
