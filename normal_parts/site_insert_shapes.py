"""Learn outlines of synthetic insertions with reflective textures."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_faint_parts as faint


def features(image):
    b, g, r = cv.split(image.astype("f"))
    return np.concatenate((faint.features(g), np.stack(((r - g) / 12, (b - g) / 12))))


def insert(dest, pieces, rng):
    n = len(dest)
    y, x = np.mgrid[:n, :n].astype("f")
    a = rng.uniform(-np.pi, np.pi)
    b, c = rng.uniform(24, n - 24, 2)
    u = (x - b) * np.cos(a) + (y - c) * np.sin(a)
    v = (y - c) * np.cos(a) - (x - b) * np.sin(a)
    h, w = rng.uniform(18, 70), rng.uniform(4, 32)
    grid = np.stack((u / h * 55 + 60, v / w * 24 + 32), -1).astype("f")
    donor = pieces[rng.integers(len(pieces))]
    src = cv.remap(donor, grid, None, cv.INTER_LINEAR).astype("f")
    p = rng.choice([2, 4, 8])
    mask = (u / h) ** p + (v / w) ** p < 1
    tint = rng.normal(0, 9, 3)
    tint[1] = 0
    patch = (src - 110) * rng.uniform(0.4, 1) + rng.uniform(62, 157)
    if rng.random() < 0.6:
        for _ in range(rng.integers(1, 4)):
            rad = rng.uniform(3, w)
            d = np.hypot(u - rng.uniform(-h, h), v - rng.uniform(-w, w))
            patch = np.where(d < rad, patch * rng.uniform(0.25, 0.7), patch)
            patch += np.exp(-(((d - rad) / rng.uniform(1, 3)) ** 2)) * rng.uniform(
                40, 130
            )
    patch = cv.GaussianBlur(patch, (5, 5), rng.uniform(0.5, 1.3))
    alpha = cv.GaussianBlur(mask.astype("f"), (7, 7), rng.uniform(0.7, 1.5))[
        ..., None
    ] * rng.uniform(0.8, 1)
    return np.uint8(
        np.clip(dest * (1 - alpha) + alpha * (patch[..., None] + tint), 0, 255)
    ), mask


def examples(images, pieces, centers, seed, n=2400):
    rng = np.random.default_rng(seed)
    result = []

    for k in range(n):
        i = rng.integers(len(images))
        v, u = centers[rng.integers(len(centers))] - 48
        dest = images[i][v : v + 96, u : u + 96]
        if k % 2:
            dest, m = insert(dest, pieces, rng)
        else:
            m = np.zeros((96, 96), "B")
        result.append((features(dest), m.astype("f")))
    return [torch.tensor(np.stack(col)) for col in zip(*result, strict=True)]


def detail(gray, mask):
    g = gray.astype("f")
    return np.mean(abs(g - cv.blur(g, (5, 5)))[mask])


@dataclass
class Reference:
    region: np.ndarray
    frequency: np.ndarray
    area: int
    dark: float
    bright: float
    spread: float
    texture: float
    low: float
    high: float


def reference(pieces, region, freq):
    pattern = (
        cv.threshold(np.median(pieces, 0).astype("B"), 0, 1, cv.THRESH_OTSU)[1] > 0
    )
    if not pattern.any():
        return None
    lower, dark, bright = np.percentile(pieces[:, pattern], [25, 30, 75])
    texture = np.percentile([detail(piece, pattern) for piece in pieces], 90)
    low, high = np.percentile(freq[region], [25, 75])
    return Reference(
        region,
        freq,
        int(pattern.sum()),
        dark,
        bright,
        bright - lower,
        texture,
        low,
        high,
    )


def candidates(ref, image, z):
    """Require evidence inside the recurring region, but keep the full outline."""
    _, labels = cv.connectedComponents(np.uint8(z > -4))
    weights = np.bincount(
        labels.ravel(), weights=(ref.region * (z + 2).clip(0, 6)).ravel()
    )
    g = faint.gray(image)
    for k in np.argsort(-weights):
        if weights[k] <= ref.area / 32:
            break
        if not k:
            continue
        part = labels == k
        mask = cv.resize(np.float32(part), g.shape[::-1]) > 0.5
        area = mask.sum()
        if not ref.area / 4 < area < 3 * ref.area:
            continue
        med, bright, top = np.percentile(g[mask], [50, 90, 99])
        if med >= ref.dark:
            continue
        width, length = sorted(
            cv.minAreaRect(np.column_stack(np.where(mask)).astype("f"))[1]
        )
        frequency = ref.frequency[part].mean()
        # Thin objects have fewer score cells. Require a stronger core on them.
        if length > 6 * width:
            threshold = -2
        elif weights[k] <= ref.area / 16:
            continue
        elif area > ref.area and top - bright > ref.spread and frequency > ref.low:
            threshold = -4
        elif (
            bright > ref.bright
            and frequency > ref.high
            and detail(g, mask) > ref.texture
        ):
            threshold = -3
        else:
            continue
        yield weights[k], part, threshold


def outline(z, part, threshold, shape):
    _, labels = cv.connectedComponents(np.uint8(part & (z > threshold)))
    if not labels.max():
        return None
    k = 1 + np.bincount(labels[part])[1:].argmax()
    mask = cv.resize(np.float32(labels == k), shape[::-1]) > 0.5
    # Extend broad objects by half the network stride at the boundary.
    if threshold == -2:
        return mask
    return (
        cv.dilate(np.uint8(mask), cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
        > 0
    )


@dataclass
class Model:
    net: torch.nn.Module
    ref: Reference
    limit: float


def calibrate(net, ref, validation):
    limit = max(
        (
            w
            for im in validation
            for w, _, _ in candidates(ref, im, faint.reflect(net, features(im)))
        ),
        default=0.0,
    )
    return Model(net, ref, limit)


def fit(images, validation, seeds=(42, 7)):
    if not len(images) or not len(validation):
        return None
    location = faint.locations(images)
    if location is None:
        return None
    centers, region, freq = location
    pieces = faint.donors(images)
    if pieces is None:
        return None
    ref = reference(pieces, region, freq)
    if ref is None:
        return None
    return [
        calibrate(
            faint.train(examples(images, pieces, centers, seed), seed, 1000),
            ref,
            validation,
        )
        for seed in seeds
    ]


def propose(model, image, previous_area):
    if previous_area > 3 * model.ref.area:
        return None
    z = faint.reflect(model.net, features(image))
    for weight, part, threshold in candidates(model.ref, image, z):
        if weight <= model.limit:
            break
        if threshold == -2 and previous_area:
            continue
        return outline(z, part, threshold, image.shape[:2])
    return None
