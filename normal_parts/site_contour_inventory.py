"""Verify length alarms with independent contour locations and leftover material."""

from functools import partial

import cv2 as cv
import numpy as np

from . import extent_sets
from . import site_joint_residue as residue
from .site_color_review import area_budget
from .site_partial_component import candidates

METHODS = (
    "learned",
    "pair_only",
    "separated",
    "explained",
    "duplicates",
    "contour_partner",
)


def locate(rows, sizes, *, min_levels=3):
    """Align unordered segment endpoints across independent intensity levels."""
    records = []
    for size in sizes:
        sub = rows[abs(rows[:, 0] / size - 1) < 0.06]
        if not len(sub):
            return None
        direction = np.c_[np.cos(sub[:, 4]), np.sin(sub[:, 4])]
        half = direction * sub[:, :1] / 2
        pts = sub[:, None, 2:4] + np.stack([-half, half], axis=1)
        direct = np.linalg.norm(pts[:, None] - pts[None], axis=3).max(2)
        reverse = np.linalg.norm(pts[:, None] - pts[None, :, ::-1], axis=3).max(2)
        near = np.minimum(direct, reverse) < min(sizes) * 0.15
        k = near.sum(1).argmax()
        if len(np.unique(sub[near[k], 5])) < min_levels:
            return None
        aligned = np.where((direct[k] < reverse[k])[:, None, None], pts, pts[:, ::-1])
        records.append(np.median(aligned[near[k]], 0))
    return np.stack(records)


def measure(image, points, model, net, roi, sizes):
    pair = locate(extent_sets.proposals(image), sizes)
    if pair is None:
        return None
    centers = points[: model.population.count, 1:].astype(int)
    mask = np.zeros(image.shape[:2], "B")
    for x, y in centers:
        cv.circle(mask, (x, y), len(model.pattern) // 2, 1, -1)
    lines = np.zeros((len(pair), *mask.shape), "B")
    for line, (a, b) in zip(lines, np.rint(pair).astype(int), strict=True):
        cv.line(line, tuple(a), tuple(b), 1)
        cv.line(mask, tuple(a), tuple(b), 1, round(min(sizes) / 4))
    dist = cv.distanceTransform(1 - lines.max(0), cv.DIST_L2, 5)
    clearance = dist[centers[:, 1], centers[:, 0]].min()
    size, rest = residue.residual(net, residue.texture(image), roi, mask)
    return size, clearance, rest, lines


def duplicate(ends, masks, limits, rest, lines):
    """Require two distinct template matches of the same expected length."""
    expected, tolerance, _ = limits
    for j, length in enumerate(ends):
        distance = abs(expected - length)
        k = distance.argmin()
        if distance[k] > tolerance:
            continue
        extra = masks[j, k]
        if (extra[::2, ::2] & rest).sum() <= rest.sum() / 2:
            continue
        coverage = (masks[:, k] & lines[k]).sum((1, 2))
        other = coverage.argmax()
        if other == j or coverage[other] <= lines[k].sum() / 2:
            continue
        if abs(ends[other] - expected[k]) <= tolerance:
            return (extra | masks[other, k]).astype(bool)
    return None


def contour_partner(ends, masks, limits, rest, lines):
    """Use the independent contour even if the dense detector missed its partner."""
    expected, tolerance, _ = limits
    radius = max(1, round(min(expected) / 4))
    for j, length in enumerate(ends):
        distance = abs(expected - length)
        k = distance.argmin()
        extra = masks[j, k]
        if distance[k] > tolerance or (extra[::2, ::2] & rest).sum() <= rest.sum() / 2:
            continue
        if (extra & lines[k]).sum() > lines[k].sum() / 2:
            continue
        partner = cv.dilate(
            lines[k], cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        )
        return (partner | extra).astype(bool)
    return None


def review(measurement, max_area, min_clearance, templates, limits):
    area, clearance, rest, lines = measurement
    empty = np.zeros(lines.shape[1:], bool)
    changes = {"pair_only": empty}
    if clearance < min_clearance:
        return changes
    changes["separated"] = empty
    if area <= max_area:
        changes.update(explained=empty, duplicates=empty, contour_partner=empty)
    else:
        _, ends, masks, _ = templates()
        mask = duplicate(ends, masks, limits, rest, lines)
        if mask is not None:
            changes["duplicates"] = mask
        partner = contour_partner(ends, masks, limits, rest, lines)
        if partner is not None:
            changes["contour_partner"] = partner
    return changes


def extend(root, previous, inventory, origins, captures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["learned"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captures:
        return result
    sizes = extent_sets.modes(
        [extent_sets.proposals(im) for im in load_normals(root / "train/good")[::8]]
    )
    if len(sizes) != 2:
        return result
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    for s, (net, roi, _, points) in captures.items():
        model, span = inventory[s]
        shape, context = origins[s]
        normal = []
        for image, p in zip(val, candidates(model, val)[0], strict=True):
            obs = measure(image, p, model, net, roi, sizes)
            if obs is not None:
                normal.append(obs[:2])
        if len(normal) < len(val) / 2:
            continue
        areas, distances = np.asarray(normal).T
        budget = 2 * area_budget(span)
        for i, (path, row, p) in enumerate(
            zip(paths, result[s]["learned"], points, strict=True)
        ):
            if shape[i][2] or row[2] != context[i][2] or not 0 < row[2] <= budget:
                continue
            image = read(path)
            obs = measure(image, p, model, net, roi, sizes)
            if obs is None:
                continue
            changes = review(
                obs,
                areas.max(),
                distances.min(),
                partial(residue.span_masks, span, image, p, model),
                span.limits,
            )
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in changes.items():
                result[s][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
