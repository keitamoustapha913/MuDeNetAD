"""Recheck conflicting length estimates using material near the predicted ends."""

import cv2 as cv
import numpy as np

from . import extent_dense, extent_sets
from .site_contour_inventory import locate
from .site_joint_residue import hull
from .site_partial_component import candidates
from .site_patch_palette import connected

METHODS = ("joint_boundary", "periodic", "rough_patch", "anchors")


def continuation(image, grid, expected, period):
    """Measure repetition between the short and long endpoint hypotheses."""
    start, end = expected
    n = 2 * (end - start)
    u = (grid[24, 6] - grid[24, 5]) / 2
    v = grid[25, 5] - grid[24, 5]
    xy = (
        grid[24, start]
        + np.arange(n)[None, :, None] * u
        + np.arange(-24, 25)[:, None, None] * v
    )
    g = cv.remap(image, xy.astype("f"), None, cv.INTER_LINEAR)[:, :, 1].astype("f")
    spectrum = abs(np.fft.rfft(g - cv.blur(g, (7, 1)), axis=1)) / n
    k = round(n / period)
    strength = spectrum[:, max(1, k - 1) : k + 2].max(1)
    return strength / (spectrum[:, 1:].mean(1) + 0.1)


def extension_mask(shape, grid, ends, expected, strength):
    rows = np.flatnonzero(strength > strength.mean() / 2)
    if len(rows) < 2:
        return None
    a, b = rows[0], rows[-1]
    lo, hi = min(ends, expected[0]), expected[1]
    corners = grid[[a, b, b, a], [lo, lo, hi, hi]]
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


def roughness(image, points, model, pair, sizes):
    """Suppress regular edges and known parts before looking for interrupted material."""
    valid = model.boundary.astype("B").copy()
    near = np.zeros_like(valid)
    half = round(min(sizes) / 8)
    for _, x, y in points[: model.population.count]:
        cv.circle(valid, (int(x), int(y)), 2 * half, 0, -1)
    for a, b in np.rint(pair).astype(int):
        cv.line(valid, tuple(a), tuple(b), 0, 2 * half + 1)
        cv.line(near, tuple(a), tuple(b), 1, 6 * half)
        for p in (a, b):
            cv.circle(valid, tuple(p), round(min(sizes) / 6), 0, -1)
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    valid *= near
    dx = cv.Sobel(g, cv.CV_32F, 1, 0) * valid
    dy = cv.Sobel(g, cv.CV_32F, 0, 1) * valid
    mag = np.hypot(dx, dy)
    norm = np.maximum(mag, 1)

    def avg(x):
        return cv.blur(x, (13, 13))

    coherence = np.hypot(
        avg((dx * dx - dy * dy) / norm), avg(2 * dx * dy / norm)
    ) / np.maximum(avg(mag), 1)
    return avg(abs(g - cv.blur(g, (5, 5))) * valid * (g < 128)) * (1 - coherence)


def anchor_mask(image, field, pair, sizes):
    y, x = np.unravel_index(field.argmax(), field.shape)
    tip = min(pair.reshape(-1, 2), key=lambda p: np.linalg.norm(p - [x, y]))
    radius = round(min(sizes) / 4)
    if np.linalg.norm(tip - [x, y]) > 2 * radius:
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    window = np.zeros_like(gray)
    cv.circle(window, (int(x), int(y)), radius, 1, -1)
    _, _, dark, _ = cv.minMaxLoc(cv.blur(gray, (3, 3)), mask=window)
    mask = np.zeros_like(gray)
    # Start just beyond the tip, leaving the intact part outside the outline.
    for p in (tip + (dark - tip) * 0.25, [x, y], dark):
        cv.circle(mask, tuple(np.rint(p).astype(int)), max(1, radius // 3), 1, -1)
    return hull(mask > 0)


def calibrate(images, points, model, span, period, sizes):
    expected, tol, _ = span.limits
    groups = [[], []]
    peaks = []
    for im, p in zip(images, points, strict=True):
        _, ends, grids = extent_dense.observe(im, span.dense)
        for end, g in zip(ends[:2], grids[:2], strict=True):
            diff = abs(expected - end)
            if diff.min() <= tol:
                groups[diff.argmin()].append(
                    continuation(im, g, expected, period).mean()
                )
        pair = locate(extent_sets.proposals(im), sizes)
        if pair is not None:
            peaks.append(roughness(im, p, model, pair, sizes).max())
    if not all(groups) or not peaks:
        return None
    return max(max(groups[0]), np.mean([max(groups[0]), np.median(groups[1])])), max(
        peaks
    )


def predict(image, points, model, span, period, sizes, limits, area):
    expected, tol, _ = span.limits
    _, ends, grids = extent_dense.observe(image, span.dense)
    if area and max(abs(ends[:2] - expected[0])) <= tol:
        responses = np.stack(
            [continuation(image, g, expected, period) for g in grids[:2]]
        )
        j = responses.mean(1).argmax()
        if responses[j].mean() > limits[0]:
            mask = extension_mask(
                image.shape[:2], grids[j], ends[j], expected, responses[j]
            )
            if mask is not None:
                return dict.fromkeys(METHODS[1:], mask)
    if area or min(ends[:2]) < expected[1] - tol or max(ends[:2]) <= expected[1] + tol:
        return {}
    pair = locate(extent_sets.proposals(image), sizes)
    if pair is None:
        return {}
    field = roughness(image, points, model, pair, sizes)
    if field.max() <= limits[1]:
        return {}
    patch = connected(
        field > field.max() * 0.2, np.unravel_index(field.argmax(), field.shape)
    )
    mask = anchor_mask(image, field, pair, sizes)
    return {"rough_patch": patch, "anchors": patch if mask is None else mask}


def extend(root, previous, inventory, captures, pitches):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["joint_boundary"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captures or not pitches:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::8]])
    if len(sizes) != 2:
        return result
    val = load_normals(root / "validation/good")
    for s in captures.keys() & pitches.keys():
        model, span = inventory[s]
        period = pitches[s].period
        if not period or period < 2 or np.diff(span.limits[0])[0] < 3:
            continue
        limits = calibrate(val, candidates(model, val)[0], model, span, period, sizes)
        if limits is None:
            continue
        for i, (path, row, p) in enumerate(
            zip(paths, result[s]["joint_boundary"], captures[s][3], strict=True)
        ):
            if row[2] > len(model.pattern) ** 2:
                continue
            image = read(path)
            changes = predict(image, p, model, span, period, sizes, limits, row[2])
            if not changes:
                continue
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
