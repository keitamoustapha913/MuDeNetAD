"""Review enclosure damage and unfamiliar objects after inventory inference."""

import cv2 as cv
import numpy as np


def interior(gray, level):
    """Fit the four sides of a dominant package, excluding outlying torn edges."""
    contours = cv.findContours(
        np.uint8(gray > level), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]
    if not contours:
        return None
    contour = max(contours, key=cv.contourArea)
    if cv.contourArea(contour) < 0.25 * gray.size:
        return None
    hull = np.zeros_like(gray)
    cv.drawContours(hull, [contour], -1, 1, -1)
    y, x = np.indices(gray.shape, dtype="f")
    distance = np.full_like(x, np.inf)
    for field, a, b in [(hull, x, y), (hull.T, y, x)]:
        idx = np.flatnonzero(field.any(0))
        idx = idx[len(idx) // 20 : -len(idx) // 20]
        for arr, sign in [(field, 1), (field[::-1], -1)]:
            line = arr[:, idx].argmax(0)
            if sign < 0:
                line = len(field) - 1 - line
            good = np.ones(len(idx), bool)
            for _ in range(4):
                if good.sum() < 3:
                    return None
                slope, offset = np.polyfit(idx[good], line[good], 1)
                residual = line - idx * slope - offset
                good = abs(residual) < max(3, 2 * np.median(abs(residual)))
            distance = np.minimum(distance, sign * (b - a * slope - offset))
    return distance


def opening(gray, level):
    distance = interior(gray, level + 3)
    if distance is None:
        return 0, None
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        np.uint8((distance > 9) & (gray < level))
    )
    if len(stats) < 2:
        return 0, None
    index = 1 + stats[1:, 4].argmax()
    size = stats[index, 4]
    _, extended = cv.connectedComponents(np.uint8((distance > 2) & (gray < level + 3)))
    area = extended == extended[labels == index][0]
    return size, (cv.dilate(area.astype("B"), np.ones((7, 7), "B")) > 0) & (
        distance > 1
    )


def rays(radius):
    angle = np.arange(128) * np.pi / 64
    return (
        np.stack([np.cos(angle), np.sin(angle)], 1)[:, None, :]
        * np.arange(81)[None, :, None]
        * radius
        / 25
    )


def holes(gray, grid):
    """Measure clear inner radii across directions, ignoring isolated reflections."""
    h, w = gray.shape
    scale = grid[0, 25, 0] / 25
    small = cv.resize(
        cv.GaussianBlur(gray, (3, 3), 0.65),
        (round(w / (2 * scale)), round(h / (2 * scale))),
        interpolation=cv.INTER_AREA,
    )
    circles = cv.HoughCircles(
        small, cv.HOUGH_GRADIENT, 1, 16, param1=55, param2=20, minRadius=9, maxRadius=17
    )
    if circles is None:
        return
    for x, y, _ in circles[0] * 2 * scale:
        sample = cv.remap(
            gray, np.float32(grid + [x, y]), None, cv.INTER_LINEAR
        ).astype("f")
        bg = np.median(sample[:, :12])
        crossing = (sample[:, 8:36] > bg + 20).argmax(1) + 8
        yield np.percentile(crossing, 10), np.median(crossing), (x, y), sample


def annulus(shape, record, scale):
    _, inner, (x, y), sample = record
    edge = np.mean(np.minimum(abs(sample[:, 3:] - sample[:, :-3]), 30), 0)
    peak = 31 + edge[31:].argmax()
    band = np.flatnonzero(edge[31:] >= edge[peak] * 0.62) + 31
    outer = (peak + band.max()) / 2 + 1.5
    yy, xx = np.indices(shape)
    distance = np.hypot(xx - x, yy - y) / scale
    return (distance <= outer) & (distance >= inner)


def unexplained(gray, prob, region):
    """Retain a connected textured area outside the learned part silhouettes."""
    gray = gray.astype("f")
    texture = cv.blur(abs(gray - cv.blur(gray, (5, 5))), (7, 7))
    coverage = cv.resize(prob.sum(0), gray.shape[::-1])
    raw = np.uint8((texture > 9) & (coverage < 0.6) & region)
    obj = cv.morphologyEx(raw, cv.MORPH_CLOSE, np.ones((9, 9), "B"))
    _, labels, stats, _ = cv.connectedComponentsWithStats(obj)
    if len(stats) < 2:
        return 0, None
    index = 1 + stats[1:, 4].argmax()
    return stats[index, 4], labels == index


def ends(gray, prob, radius):
    """Align the two ends of each long neural foreground component."""
    field = cv.resize(prob[2], gray.shape[::-1])
    _, labels, stats, centers = cv.connectedComponentsWithStats(np.uint8(field > 0.5))
    y, x = np.mgrid[-13:14, -48:2] * (radius / 25)
    for i in np.argsort(-stats[1:, 4])[:2] + 1:
        if stats[i, 4] < max(3, radius**2 / 2):
            continue
        xy = np.column_stack(np.where(labels == i)[::-1])
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        along = (xy - centers[i]) @ axis
        if np.ptp(along) < 1.8 * radius:
            continue
        tips = []
        light = []
        for d, length in [(axis, along.max()), (-axis, -along.min())]:
            tip = centers[i] + d * length
            points = tip + x[..., None] * d + y[..., None] * [-d[1], d[0]]
            patch = cv.remap(gray, np.float32(points), None, cv.INTER_LINEAR)
            light.append(np.mean(patch > 225))
            tips.append(tip)
        yield max(light), tips


def localize(gray, prob, region, centers, grid, reflection):
    """Narrow a warning that would otherwise mark every visible component."""
    size, residual = unexplained(gray, prob, region)
    scale = grid[0, 25, 0] / 25
    centers = (centers + 0.5) * gray.shape[::-1] / [256, 192] - 0.5
    values = np.stack(
        [
            cv.remap(gray, np.float32(grid[:, :27] + c), None, cv.INTER_LINEAR)
            for c in centers
        ]
    )
    light = values[:, :, :10].mean((1, 2))
    if light.max() > 115:
        out = np.zeros_like(gray)
        cv.circle(
            out,
            tuple(np.rint(centers[light.argmax()]).astype(int)),
            round(13 * scale),
            1,
            -1,
        )
        return out > 0
    if size > 1000 * scale**2:
        return residual
    # Without a recognizable reflective end, either orientation is possible.
    weak = np.zeros_like(gray)
    rods = list(ends(gray, prob, 25 * scale))
    for strength, tips in rods:
        if strength < reflection * (2 if len(rods) == 1 else 1):
            for tip in tips:
                cv.circle(
                    weak,
                    tuple(np.rint(tip).astype(int)),
                    round((34 if len(rods) == 1 else 26) * scale),
                    1,
                    -1,
                )
    if weak.any():
        return weak > 0
    signal = values[:, :, 16:22].mean(2)
    smooth = np.mean([np.roll(signal, k, 1) for k in range(-2, 3)], 0)
    if smooth.min() < 85:
        out = np.zeros_like(gray)
        for obj, sector in zip(centers, smooth, strict=True):
            for point in grid[sector < 95, 19] + obj:
                cv.circle(
                    out, tuple(np.rint(point).astype(int)), round(6 * scale), 1, -1
                )
        return out > 0
    return residual


def calibrate(train, val, radius, region, model):
    from .site_visible_parts import maps

    grid = rays(radius)
    border = [
        np.median(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY)[: max(1, round(im.shape[0] * 0.04))]
        )
        for im in train[::4]
    ]
    level = round(1.5 * np.median(border))
    inner = cv.erode(region.astype("B"), np.ones((31, 31), "B")) > 0
    gaps = []
    diameters = []
    textures = []
    reflections = []
    for im, prob in zip(val, maps(val, model), strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        reflections.extend(value for value, _ in ends(gray, prob, radius))
        gaps.append(opening(gray, level)[0])
        diameters.extend(r[0] for r in holes(gray, grid))
        textures.append(unexplained(gray, prob, inner)[0])
    if not diameters:
        return None

    reflection = np.median(reflections) * 0.5 if reflections else 0

    def inspect(im, mask, bulk, prob, centers, *, complete=False):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        ring = max(holes(gray, grid), key=lambda r: r[0], default=None)
        if ring is not None and ring[0] > 1.15 * max(diameters):
            return annulus(gray.shape, ring, radius / 25)
        if bulk or not mask.any():
            size, tear = opening(gray, level)
            if size > max(gaps):
                return tear
            size, extra = unexplained(gray, prob, inner)
            if size > 1.3 * max(textures):
                return extra
        if bulk and complete:
            # Independent contours account for the parts. Opening and extra
            # material checks above still take precedence over this decision.
            return np.zeros_like(mask)
        if bulk:
            narrow = localize(gray, prob, inner, centers, grid, reflection)
            if narrow is not None:
                return narrow
        return mask

    return inspect
