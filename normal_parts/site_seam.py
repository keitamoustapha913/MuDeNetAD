"""Refine missing silhouette edges with roughness evidence in two orientations."""

import cv2 as cv
import numpy as np

from . import outline_repair as seam
from .stable_outline import StableOutline


def scan(model, image, *, controls=True):
    labels, scores = model.outline.fields(image)["learned"]
    local = seam.local_gaps(labels, scores, model.local)
    if not local.any():
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    field = model.boundary.response(gray)
    transverse = model.boundary.response(gray.T.copy()).T if controls else None
    prior = cv.resize(model.outline.prior, local.shape[::-1]) > 0.5
    observed = seam.gray(image) > model.outline.threshold
    region, touched = seam.envelope(observed, prior, local, {})
    core = seam.follow(local, ~observed & region & seam.dilate(local, 40))
    return int(local.sum()), touched, (core, region, field, transverse)


def candidates(core, region, field, transverse):
    mask = seam.dilate(core, 4)
    for name, value in [
        ("original", field),
        ("transpose", transverse),
        ("mean", (field + transverse) / 2),
        ("intersection", np.minimum(field, transverse)),
        ("union", np.maximum(field, transverse)),
    ]:
        yield name, seam.merge(mask, value) & region


def supported(area, local, touched, size):
    return bool(
        area
        and size
        and (2 * max(size, area) <= 3 * min(size, area) or (touched and local > area))
    )


def inspect(train, val, photos, prior, seed):
    model = StableOutline.learn(train, val, seed)
    for image, old in zip(photos, prior, strict=True):
        record = (
            scan(model, image, controls=False)
            if model is not None and old.any()
            else None
        )
        if record:
            local, touched, fields = record
            core, region, field, _ = fields
            repair = seam.merge(seam.dilate(core, 4), field) & region
            if supported(old.sum(), local, touched, repair.sum()):
                yield repair
                continue
        yield old
