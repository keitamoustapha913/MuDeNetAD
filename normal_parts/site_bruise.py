"""Learn local surface violations on components discovered from healthy images."""

import cv2 as cv
import numpy as np
import torch

from normal_parts.discontinuity import SurfaceNet

from .area_landmarks import learn_landmarks


def distress(crop, rng):
    n = len(crop)
    mask = np.zeros((n, n), "f")
    center = tuple(map(int, rng.integers(10, n - 10, 2)))
    r = int(rng.integers(4, 21))
    minor = int(rng.integers(1, r + 1))
    cv.ellipse(mask, center, (r, minor), rng.uniform(0, 180), 0, 360, 1, -1)
    if rng.random() < 0.5:
        mask = cv.dilate(mask, np.ones((3, 3), "B")) - mask
    alpha = cv.GaussianBlur(mask, (0, 0), rng.uniform(0.5, 2.4)) * rng.uniform(0.5, 1)
    shift = rng.choice([-1, 1]) * rng.uniform(24, 115)
    altered = (
        crop.astype("f") + shift + rng.normal(0, 18, 3) + rng.normal(0, 8, (n, n, 1))
    )
    out = crop + (np.clip(altered, 0, 255) - crop) * alpha[:, :, None]
    return np.uint8(out), mask


def crops(im, points, r):
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(im, (2 * r, 2 * r), tuple(map(float, p[:2]))),
                (96, 96),
                interpolation=cv.INTER_AREA,
            )
            for p in points[:-1]
        ]
    )


def train_surface(train, points, r, seed):
    cubes = np.concatenate(
        [crops(im, p, r) for im, p in zip(train, points, strict=True)]
    )
    return SurfaceNet.learn(cubes, seed, steps=650, damage=distress, clean_every=3)


@torch.no_grad()
def fields(net, images, points, r):
    x = torch.from_numpy(
        np.concatenate([crops(im, p, r) for im, p in zip(images, points, strict=True)])
    )
    return (
        torch.cat([net(z) for z in x.split(16)])
        .numpy()
        .reshape(len(images), -1, 48, 48)
    )


def surface(field):
    y, x = np.mgrid[:48, :48]
    inside = (y - 23.5) ** 2 + (x - 23.5) ** 2 < 16**2
    return np.where(inside, cv.blur(field, (7, 7)), -np.inf)


def calibrate(f, points):
    return float(points[:, :-1, 2].min()), float(
        max(surface(v).max() for row in f for v in row)
    )


def project(field, p, r, shape, threshold=0):
    scores = surface(field)
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    hot = np.uint8(field > threshold)
    _, labels = cv.connectedComponents(hot)
    i, j = np.where(hot)
    if not len(i):
        return np.zeros(shape, bool)
    idx = np.argmin((i - y) ** 2 + (j - x) ** 2)
    blob = labels == labels[i[idx], j[idx]]
    scale = 2 * r / 48
    matrix = np.array(
        [[scale, 0, p[0] - 23.5 * scale], [0, scale, p[1] - 23.5 * scale]]
    )
    return (
        cv.warpAffine(np.uint8(blob), matrix, shape[::-1], flags=cv.INTER_NEAREST) > 0
    )


def predict(fields, points, r, shape, limits, guard=True, threshold=0):
    floor, limit = limits
    result = np.zeros(shape, bool)
    for field, p in zip(fields, points[:-1], strict=True):
        if (not guard or p[2] >= floor) and surface(field).max() > limit:
            result |= project(field, p, r, shape, threshold)
    return result


def learn(train, val, seed):
    detector = learn_landmarks(train, seed, refine=True)
    if not hasattr(detector, "radius"):
        # The fallback landmark classifier has no learned scale.
        return lambda images, guard=True: [
            np.zeros(im.shape[:2], bool) for im in images
        ]
    r = round(detector.radius * max(train.shape[1:3]) / 96)

    def locate(images):
        return np.stack([np.column_stack(detector.locate(im)) for im in images])

    net = train_surface(train, locate(train), r, seed)

    def analyze(images):
        points = locate(images)
        return fields(net, images, points, r), points

    limits = calibrate(*analyze(val))

    def inspect(images, guard=True):
        f, points = analyze(images)
        return [
            predict(row, p, r, im.shape[:2], limits, guard)
            for im, row, p in zip(images, f, points, strict=True)
        ]

    return inspect


def complete(inspect, images, prior, *, material_route):
    """Inspect empty regions only when normal training selected material analysis."""
    if len(images) != len(prior):
        raise ValueError("Missing prior masks")
    out = list(prior)
    if material_route:
        ids = [i for i, m in enumerate(prior) if not m.any()]
        if ids:
            for i, mask in zip(ids, inspect([images[i] for i in ids]), strict=True):
                out[i] = mask
    return out
