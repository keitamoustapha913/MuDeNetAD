"""Review a pair using aligned normal surfaces and the color of its link."""

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree


def bodies(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    size = max(3, (int(min(gray.shape) / 10) - 1) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    mask = cv.morphologyEx(np.uint8(gray > 35), cv.MORPH_OPEN, kernel)
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    rows = np.zeros((3, 6))
    for i, c in enumerate(sorted(contours, key=cv.contourArea, reverse=True)[:3]):
        (x, y), (w, h), a = cv.minAreaRect(c)
        if abs(a) > 45:
            w, h, a = h, w, a - np.sign(a) * 90
        rows[i] = x, y, w, h, a, cv.contourArea(c)
    return rows


def project(row, shape, x, y):
    """Align the two inward-facing edges to the same side of a unit square."""
    cx, cy, w, h, angle, _ = row
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    dx = (x - 0.5) * w * (1 if cx < shape[1] / 2 else -1)
    dy = (y - 0.5) * h
    return np.stack((cx + c * dx - s * dy, cy + s * dx + c * dy), -1).astype("f")


def face(im, row):
    y, x = np.mgrid[0:1:96j, 0:1:64j]
    return cv.remap(im, project(row, im.shape, x, y), None, cv.INTER_LINEAR)


def paint(mask, row, left=0, right=1, top=0, bottom=1):
    corners = project(
        row,
        mask.shape,
        np.array([left, right, right, left]),
        np.array([top, top, bottom, bottom]),
    )
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)


def link(im, rows):
    """Estimate the color of a continuous ridge between separated bodies."""
    left, right = sorted(rows[:2], key=lambda b: b[0])
    start, end = round(left[0] + left[2] * 0.55), round(right[0] - right[2] * 0.55)
    if end - start < max(left[2], right[2]):
        return None
    gap = im[:, start:end]
    gray = cv.cvtColor(gap, cv.COLOR_BGR2GRAY)
    ridge = cv.erode(gray, np.ones((3, 21), "B"))
    y = cv.blur(ridge.astype("f"), (17, 5)).argmax(0)
    return np.median(gap[y, np.arange(len(y))], 0), start, end


def trace(im, color, start, end):
    gap = im[:, start:end]
    near = np.linalg.norm(gap.astype("f") - color, axis=2) < 60
    support = cv.morphologyEx(near.astype("B"), cv.MORPH_OPEN, np.ones((3, 13), "B"))
    n, labels, stats, _ = cv.connectedComponentsWithStats(support)
    if n < 2:
        return None
    idx = 1 + stats[1:, cv.CC_STAT_WIDTH].argmax()
    if stats[idx, cv.CC_STAT_WIDTH] < 0.7 * gap.shape[1]:
        return None
    out = np.zeros(im.shape[:2], bool)
    out[:, start:end] = labels == idx
    return out


def residue(im, pair):
    mask = np.uint8(cv.cvtColor(im, cv.COLOR_BGR2GRAY) > 40)
    occupied = np.zeros_like(mask)
    for r in pair[:2]:
        paint(occupied, r, -0.08, 1.08, -0.08, 1.08)
    mask[occupied > 0] = 0
    size = max(3, round(min(mask.shape) * 0.07) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    return cv.morphologyEx(
        mask, cv.MORPH_OPEN, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0
    )


def whole(out, row):
    # A rotated bounding box includes background around rounded edges.
    inset = 0.5 * (1 - np.sqrt(min(1, row[5] / (row[2] * row[3]))))
    paint(out, row, inset, 1 - inset, inset, 1 - inset)


def split_width(values):
    """Count low-contrast points bracketed by strong surface color on both sides."""
    smooth = cv.blur(values[:, values.shape[1] // 2 :], (1, 5))
    step = len(smooth) // 12
    gap = (
        (smooth[step:-step] < 0.18)
        & (smooth[: -2 * step] > 0.5)
        & (smooth[2 * step :] > 0.5)
    )
    return gap.sum(1).max()


def fragment(im, color, start, end):
    """Distinguish a short detached segment from a second complete link."""
    gap = im[:, start:end]
    near = cv.inRange(gap, color - 65, color + 65)
    a = cv.morphologyEx(near, cv.MORPH_OPEN, np.ones((3, 17), "B"))
    n, labels, stats, _ = cv.connectedComponentsWithStats(a)
    if n < 3:
        return None
    widths = stats[:, cv.CC_STAT_WIDTH] / gap.shape[1]
    first, second = np.argsort(-widths[1:])[:2] + 1
    if widths[first] < 0.85 or not 0.2 < widths[second] < 0.8:
        return None
    out = np.zeros(im.shape[:2], "B")
    out[:, start:end] = labels == second
    return out


def review(images, axis):
    """Return only overrides supported by a stable pair in the normal photographs."""
    train, val, test = (ims.swapaxes(1, 2) if axis else ims for ims in images)
    normals = [*train, *val]
    rows = np.stack([bodies(im) for im in normals])
    minimum = 0.75 * rows[:, 1, 5].min()
    if minimum <= rows[:, 2, 5].max():
        return {}
    links = [link(im, r) for im, r in zip(normals, rows, strict=True)]
    if any(v is None for v in links):
        return {}
    colors = np.stack([v[0] for v in links])
    lookup = cKDTree(colors[: len(train)])
    tolerance = max(10, 2 * lookup.query(colors[len(train) :])[0].max())
    heights = rows[:, :, 3][:, :2].ravel()
    ordered = np.sort(heights[: 2 * len(train)])
    groups = np.split(
        ordered, np.flatnonzero(np.diff(ordered) > 0.1 * np.median(ordered)) + 1
    )
    levels = np.array([np.median(g) for g in groups])
    faces = np.stack(
        [face(im, r) for im, pair in zip(normals, rows, strict=True) for r in pair[:2]]
    )
    mean = faces[: 2 * len(train)].mean((0, 1, 2))
    hi, lo = mean.argmax(), mean.argmin()

    def signal(a):
        return (a[..., hi].astype("f") - a[..., lo]) / 255

    values = signal(faces)
    ids = abs(heights[:, None] - levels).argmin(1)
    n = 2 * len(train)
    templates = np.stack(
        [np.median(values[:n][ids[:n] == k], 0) for k in range(len(groups))]
    )

    def error(a, k):
        return cv.blur(templates[k] - a, (13, 9))

    split_limit = max(map(split_width, values))
    peak = max(error(a, k).max() for a, k in zip(values, ids, strict=True))
    floor = 0.8 * values.mean((1, 2)).min()
    area = max(residue(im, r).sum() for im, r in zip(normals, rows, strict=True))
    changes = {}
    for i, im in enumerate(test):
        pair = bodies(im)
        if pair[1, 5] < minimum:
            continue
        out = np.zeros(im.shape[:2], "B")
        if pair[2, 5] >= minimum:
            whole(out, sorted(pair, key=lambda r: r[0])[1])
        else:
            for r in pair[:2]:
                k = abs(levels - r[3]).argmin()
                a = signal(face(im, r))
                d = error(a, k)
                if a.mean() < floor or (
                    d.max() > peak and split_width(a) > 1.25 * split_limit
                ):
                    whole(out, r)
                elif d.max() > peak:
                    x, y, w, h = cv.boundingRect(np.uint8(d > 0.5 * d.max()))
                    if w >= d.shape[1] / 3 and h < d.shape[0] / 2:
                        x = min(x, int(d.shape[1] * 0.3))
                        w = d.shape[1] - x
                    paint(out, r, x / 64, (x + w) / 64, y / 96, (y + h) / 96)
            if not out.any():
                v = link(im, pair)
                if v is not None:
                    extra = residue(im, pair)
                    if (
                        extra.sum() > area
                        and np.median(np.linalg.norm(im[extra > 0] - v[0], axis=1)) > 60
                    ):
                        out = cv.dilate(extra, np.ones((9, 9), "B"))
                    elif lookup.query(v[0])[0] > tolerance:
                        out = trace(im, *v)
                    else:
                        out = fragment(im, *v)
        if out is not None and out.any():
            changes[i] = (out.T if axis else out).astype(bool)
    return changes
