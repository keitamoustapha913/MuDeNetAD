"""Grow unusual color seeds using healthy background and component statistics."""

import cv2 as cv
import numpy as np

from .shared_field_regions import resize
from .shared_mobile_sites import chroma, objects


def learn(images, cut, background):
    sizes = []
    for im in images:
        body = resize(chroma(im) > cut, im.shape[:2])
        sizes.extend(objects(body.astype("B"))[1])
    mad = np.median(
        np.stack([cv.absdiff(im, background).max(2) for im in images]), axis=0
    )
    return float(np.median(sizes)), mad


def connected(support, seeds):
    _, labels = cv.connectedComponents(support.astype("B"))
    selected = np.unique(labels[seeds])
    return np.isin(labels, selected[selected != 0])


def expand(im, background, material, cut, stats, bridge=True):
    if not material.any():
        return material
    area, mad = stats
    # Changes at shifting dividers are common in healthy photos.
    delta = cv.absdiff(im, background).max(2)
    visible = delta > 4 * (mad + 1)
    # A saturated body already explained by the healthy palette can touch
    # a different object. Do not follow it through the contact.
    known = resize(chroma(im) > cut, im.shape[:2]) & ~cv.dilate(
        material.astype("B"), np.ones((3, 3), "B")
    ).astype(bool)
    foreground = visible & ~known
    # Bridge narrow gaps in textured objects without filling large holes.
    width = max(1, round(np.sqrt(area) / 10))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    joined = cv.morphologyEx(foreground.astype("B"), cv.MORPH_CLOSE, kernel) > 0
    chosen = connected(joined if bridge else foreground, material)
    if chosen.sum() > 3 * area:
        return material
    return chosen | material


def combine(prior, material, grown, area):
    if not material.any():
        return prior
    covered = (prior & material).sum() >= 0.5 * material.sum()
    # Protect larger position alarms when the new evidence explains little of them.
    if covered and material.sum() < 0.5 * area:
        return prior | material
    if prior.sum() > 4 * area:
        return prior | material
    return grown


def border_fraction(core, seed, radius):
    ring = (
        cv.dilate(seed.astype("B"), np.ones((2 * radius + 1,) * 2, "B")) > 0
    ) & ~seed
    return float((core & ring).sum() / max(1, ring.sum()))


def learn_border(images, cut, area):
    """Distinguish isolated bodies from partial patches using healthy components."""
    radius = max(1, round(np.sqrt(area) / 5))
    full = []
    partial = []
    for im in images:
        core = resize(chroma(im) > cut, im.shape[:2])
        _, _, labels, ids = objects(core.astype("B"))
        bounds = cv.connectedComponentsWithStats(core.astype("B"))[2]
        for idx in ids:
            x, y, w, h = bounds[idx, :4]
            roi = np.s_[
                max(0, y - radius) : y + h + radius, max(0, x - radius) : x + w + radius
            ]
            body = labels[roi] == idx
            full.append(border_fraction(core[roi], body, radius))
            # Hide half the body, once along each image dimension.
            yy, xx = np.indices(body.shape)
            for coords in (xx, yy):
                patch = body & (coords <= np.median(coords[body]))
                partial.append(border_fraction(core[roi], patch, radius))
    candidates = np.unique(np.r_[full, partial])
    errors = (np.asarray(full)[:, None] > candidates).mean(0) + (
        np.asarray(partial)[:, None] <= candidates
    ).mean(0)
    return radius, float(candidates[errors.argmin()])
