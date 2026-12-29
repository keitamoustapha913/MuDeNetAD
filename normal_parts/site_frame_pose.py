"""Separate changes to the center of a component from changes to its frame."""

import cv2 as cv
import numpy as np

from . import atlas
from .detector import box_mask


def fit(train, part, support):
    """Match only the border so missing or unfamiliar interiors do not bias pose."""
    half = np.array(part.box[2:]) // 2 + 6
    patches = []
    for image, point in zip(train, part.poses, strict=True):
        patch = atlas.patch(atlas.detail(image), point, half)
        if patch.shape != tuple(2 * half[::-1]):
            return None
        patches.append(patch.copy())
    template = np.median(patches, axis=0)
    atlas.patch(template, half, part.half)[:] = 0
    if not (template > 1).any():
        return None
    contrast = np.median(np.percentile(patches, 95, axis=(1, 2)))
    pad = int(np.ceil(np.linalg.norm(half) - min(half))) + 1
    padded = cv.copyMakeBorder(template, pad, pad, pad, pad, cv.BORDER_CONSTANT)
    center = np.array(padded.shape[::-1]) // 2
    radius = center + np.ceil(part.displacement).astype(int) + half // 3
    if (part.anchor < radius).any() or (
        part.anchor + radius > train.shape[2:0:-1]
    ).any():
        return None
    frames = []
    for angle in (0, 90, 45, -45):
        transform = cv.getRotationMatrix2D(tuple(center.astype(float)), angle, 1)
        frame = cv.warpAffine(padded, transform, padded.shape[::-1])
        band = cv.dilate(np.uint8(frame > 1), np.ones((7, 7), "B"))
        frames.append((angle, frame, band))
    core = cv.morphologyEx(support.astype("B"), cv.MORPH_CLOSE, np.ones((9, 9), "B"))
    if not core.any():
        return None

    def refine(image, inner=None):
        feature = atlas.detail(image)
        if inner is not None:
            # Search for a normal frame independently of the inner match.
            reach = round(max(part.box[2:]) * 0.2)
            search = atlas.patch(feature, inner, half + reach)
            if search.shape != tuple(2 * (half + reach)[::-1]):
                return None
            band = cv.dilate(np.uint8(template > 1), np.ones((7, 7), "B"))
            z = cv.matchTemplate(search, template, cv.TM_CCORR_NORMED, mask=band)
            _, score, _, location = cv.minMaxLoc(np.nan_to_num(z, posinf=0))
            delta = np.array(location) - reach
            point = inner + delta
            if (
                np.linalg.norm(delta) < reach * 0.5
                or (abs(delta) >= reach).any()
                or not np.isfinite(z[reach, reach])
                or score - z[reach, reach] < 0.1
                or (abs(point - part.anchor) > np.ceil(part.displacement) + 3).any()
            ):
                return None
            out = np.zeros(feature.shape, bool)
            for pos in (point, inner):
                atlas.patch(out, pos, part.half)[:] |= core > 0
            return out
        search = atlas.patch(feature, part.anchor, radius)
        candidates = []
        for angle, frame, band in frames:
            z = cv.matchTemplate(search, frame, cv.TM_CCORR_NORMED, mask=band)
            _, score, _, location = cv.minMaxLoc(np.nan_to_num(z, posinf=0))
            candidates.append((score, angle, location))
        _, angle, location = max(candidates, key=lambda row: row[0])
        point = part.anchor - radius + center + location
        patch = atlas.patch(feature, point, half)
        if np.percentile(patch, 95) < 0.4 * contrast:
            return None
        out = np.zeros(feature.shape, "B")
        if angle == 0:
            atlas.patch(out, point, part.half)[:] = core
        else:
            width, height = part.box[2:]
            corners = cv.boxPoints(
                (tuple(point.astype(float)), (width, height), -angle)
            )
            cv.fillConvexPoly(out, np.rint(corners).astype("i"), 1)
            if abs(angle) == 45:
                out |= box_mask(
                    out.shape,
                    part.anchor,
                    np.array([width, height]) // 2
                    + np.ceil(part.displacement).astype(int),
                ).astype("B")
        return out > 0

    return refine
