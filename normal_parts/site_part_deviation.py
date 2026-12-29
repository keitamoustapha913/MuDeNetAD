"""Calibrate deviations relative to each component's observed position."""

import cv2 as cv
import numpy as np

from . import atlas
from .detector import box_mask
from .site_interior_memory import strongest


def channels(image):
    b, g, r = cv.split(cv.blur(image.astype("f"), (5, 5)))
    return np.stack([(b + g + r) / 3, g - b, r - g], 2)


def learn(train, labels, part):
    half = np.array(part.box[2:]) // 2
    patches = []
    for im, p in zip(train, part.poses, strict=True):
        patch = atlas.patch(im, p, half)
        if patch.shape[:2] != tuple(2 * half[::-1]):
            return None
        patches.append(channels(patch))
    values = np.stack(patches)
    references = []
    for k in np.unique(labels):
        x = values[labels == k]
        references.append((x.mean(0), x.std(0).clip([8, 5, 5]).astype("f")))
    return references


def residual(im, k, matches, parts, models):
    out = np.zeros(im.shape[:2], "f")
    for a, ref, (_, pt) in zip(parts, models, matches, strict=True):
        half = np.array(a.box[2:]) // 2
        patch = atlas.patch(im, pt, half)
        if ref is None or patch.shape[:2] != tuple(2 * half[::-1]):
            continue
        mean, std = ref[k]
        error = abs(channels(patch) - mean) / std
        atlas.patch(out, pt, half)[:] = cv.blur(np.linalg.norm(error, axis=2), (5, 5))
    return out


def scene_reference(images):
    total = np.zeros(images.shape[1:], "f")
    squared = np.zeros_like(total)
    for image in images:
        x = channels(image)
        total += x
        squared += x * x
    mean = total / len(images)
    std = np.sqrt((squared / len(images) - mean**2).clip(0))
    return mean, std.clip([7, 4, 4]).astype("f")


def outside(image, reference, parts, matches):
    mean, std = reference
    z = cv.blur(np.linalg.norm(abs(channels(image) - mean) / std, axis=2), (5, 5))
    for part, (_, point) in zip(parts, matches, strict=True):
        z[box_mask(z.shape, point, np.array(part.box[2:]) // 2 + 6)] = 0
    return strongest(z, 3.5)


def fit(train, labels, parts, val, modes, matches):
    models = [learn(train, labels, a) for a in parts]
    peaks = [
        strongest(residual(im, k, row, parts, models), 6)[0]
        for (im, _), k, row in zip(val, modes, matches, strict=True)
    ]
    limit = 3 * max(peaks)
    scene = [scene_reference(train[labels == k]) for k in np.unique(labels)]
    ceiling = max(
        outside(im, scene[k], parts, row)[0]
        for (im, _), k, row in zip(val, modes, matches, strict=True)
    )

    def inspect(im, k, row):
        field = residual(im, k, row, parts, models)
        strength, mask = strongest(field, 6)
        if strength <= limit:
            score, candidate = outside(im, scene[k], parts, row)
            return candidate if score > ceiling else None
        # Include weaker deviations touching the strong core.
        _, labels = cv.connectedComponents(np.uint8(field > 4.5))
        grown = labels == labels[mask][0]
        if grown.sum() < 2 * mask.sum():
            mask = grown
        return mask

    return inspect
