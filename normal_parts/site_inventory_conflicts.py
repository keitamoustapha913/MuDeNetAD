"""Reconcile local warnings using independently located components."""

import cv2 as cv
import numpy as np
import torch

from . import site_pair_accounting as accounting
from . import site_pair_identity as identity
from .data import read
from .site_outer_match import reduced

POLICIES = ("surplus_profiles", "broken_rim", "independent_pair", "connected_material")


def material_areas(counts):
    """Track local material updates without an added duplicate partner."""
    names = accounting.EXTRA_POLICIES
    before = counts[:, names.index("rim"), 0]
    patch = counts[:, names.index("material"), 0]
    final = counts[:, names.index("new_alarms"), 0]
    return np.where((final != before) & (patch == final), final, 0)


def separated(pair, points, unit):
    distances = np.linalg.norm(pair[:, :, None] - points, axis=-1)
    return distances.min() > unit


def connected(probability, distance, seed, unit):
    """Grow confident pixels only through nearby likely foreground."""
    active = ((probability > 0.5) & (distance > round(unit / 3))).astype("B")
    joined = cv.morphologyEx(active, cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    _, labels = cv.connectedComponents(joined)
    selected = np.unique(labels[seed & (labels > 0)])
    if not len(selected):
        return None
    mask = np.isin(labels, selected).astype("B").repeat(2, 0).repeat(2, 1)
    width = 2 * round(unit / 4) + 1
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((width, width), "B")) > 0


@torch.no_grad()
def expand(model, image, points, pair, seed):
    mask = accounting.coverage(image.shape[:2], pair, points, model.unit)
    dist = accounting.residue.distance(mask)
    net, mu, std = model.net
    x = torch.from_numpy(accounting.residue.texture(image))
    prob = net((x - mu) / std).squeeze(-1).sigmoid().numpy()
    updated = connected(prob, dist, seed, model.unit)
    if updated is not None:
        return updated[: image.shape[0], : image.shape[1]]
    return None


def predict(model, image, row, area, is_tip, is_material):
    unchanged = (None,) * 3
    points = row[: model.count, 1:]
    reliable = row[model.count - 1, 0] > model.cutoff
    if not reliable and area > model.count * model.unit**2:
        return unchanged
    pair = accounting.locate(image, model.sizes)
    if pair is None:
        return unchanged
    shape = image.shape[:2]
    if area > accounting.coverage(shape, pair, points, model.unit).sum():
        return unchanged
    if model.rim is not None:
        x = accounting.profiles(image, points, model.reach)
        prob = accounting.sectors.score(model.rim[0], x[None])[0]
        rim = accounting.sectors.predict(
            shape, row, x, prob, model.rim, model.reach
        ).get("deformation")
        if rim is not None and 0 < rim.sum() < area:
            return (rim,) * 3
    tip = reliable and is_tip and separated(pair, points, model.unit)
    if not tip and not is_material:
        return unchanged
    size, rest = accounting.remainder(
        model.net, image, model.roi, points, pair, model.unit
    )
    if tip and size <= model.limit:
        blank = np.zeros(shape, bool)
        return None, blank, blank
    if size <= model.extra_limit:
        return unchanged
    local = (
        accounting.extra_masks(shape, rest, pair, model.sizes, model.unit, False)[0]
        if tip
        else None
    )
    grown = expand(model, image, points, pair, rest)
    return None, local, grown if grown is not None else local


def inspect(model, paths, rows, context, areas, material, initial):
    _, sizes, _, _, parts = context
    width = identity.width_from_masks(context[0][1])
    for path, row, pair, area, patch, original in zip(
        paths, rows, parts, areas, material, initial, strict=True
    ):
        if not area:
            yield None, None, None
            continue
        image = read(path)
        tip = False
        if original.sum() == area:
            mask = identity.endmask(reduced(image), pair, sizes, width)
            tip = np.array_equal(mask.repeat(2, 0).repeat(2, 1), original)
        yield predict(model, image, row, area, tip, area == patch)
