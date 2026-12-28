"""Choose between frozen color predictors on edits of healthy tracked views."""

import cv2 as cv
import numpy as np

from .site_cross_section import follow, usable
from .site_pallor import Pallor, registered


def edits(images, mask=None):
    """Remove color inside an interior disk while preserving maximum brightness."""
    rng = np.random.default_rng(83)
    for image in images:
        area = mask if mask is not None else np.ones(image.shape[:2], bool)
        distance = cv.distanceTransform(np.pad(area.astype("B"), 1), cv.DIST_L2, 5)[
            1:-1, 1:-1
        ]
        radius = max(1, round(float(distance.max()) / 3))
        centers = np.argwhere(distance > radius)
        if not len(centers):
            continue
        y, x = centers[rng.integers(len(centers))]
        disk = np.zeros(area.shape, "B")
        cv.circle(disk, (int(x), int(y)), radius, 1, -1)
        hit = disk > 0
        changed = image.copy()
        changed[hit] = image[hit].max(1, keepdims=True)
        yield changed, hit


def choose(candidates, images, mask=None):
    hits = np.zeros(len(candidates), int)
    for image, truth in edits(images, mask):
        for i, model in enumerate(candidates):
            if mask is not None:
                alarm = model.seeds(image)[-1]
                target = truth
            else:
                d = max(1, image.shape[1] // 4)
                target = truth[:, d:-d]
                above = (
                    model.maps(image) > model.limits[model.group(image), :, None, None]
                )
                alarm = above[0] & above[2]
            hits[i] += (alarm & target).any()
    return candidates[hits.argmax()], hits


def select(candidates, val):
    frames, strips = zip(*candidates, strict=True)
    frame, strip = frames[0], strips[0]
    scores = []
    if frame is not None:
        rows = [list(registered(frame.blend, image)) for image in val]
        selected = []
        for j, profile in enumerate(frame.profiles):
            if profile is None:
                selected.append(None)
                continue
            best, hits = choose(
                [f.profiles[j] for f in frames],
                [r[j][0] for r in rows if r[j] is not None],
                profile.mask,
            )
            selected.append(best)
            scores.append(hits)
        frame = Pallor(frame.blend, selected)
    if strip is not None:
        observations = [
            r[2]
            for im in val
            if (r := follow(im, strip.bridge)) is not None and usable(r[2])
        ]
        strip, hits = choose(strips, observations)
        scores.append(hits)
    return (frame, strip), scores
