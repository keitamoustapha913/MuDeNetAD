"""Learn aligned cross sections of mobile parts to distinguish glare from damage."""

import cv2 as cv
import numpy as np

from .mobile_texture import features


def strips(model, im):
    mask = cv.resize(model.net.raw(features(im)[0]), im.shape[1::-1]) > 0
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    for j in np.argsort(-stats[1:, 4])[: model.detector.count] + 1:
        pts = cv.findNonZero(np.uint8(labels == j)).reshape(-1, 2)
        if len(pts) < 3:
            continue
        center, axes = cv.PCACompute(np.float32(pts), mean=None)
        along = (pts - center) @ axes[0]
        a, b = along.min(), along.max()
        n = round(b - a)
        if not 3.5 * model.radius <= n <= 9 * model.radius:
            continue
        pad = round(1.2 * model.radius)
        y, x = np.mgrid[-pad : pad + 1, 0 : n + 1]
        g = np.float32(center + (x[..., None] + a) * axes[0] + y[..., None] * axes[1])
        gray = cv.cvtColor(cv.remap(im, g, None, cv.INTER_LINEAR), cv.COLOR_BGR2GRAY)
        yield gray, g


def geometry(views):
    samples = []
    for a in views:
        pad = len(a) // 2
        if a[:, :pad].mean() < a[:, -pad:].mean():
            a = a[:, ::-1]
        samples.append(a[:, : len(a) + pad // 2])
    if not samples:
        raise ValueError("No elongated foreground")
    typical = np.median(samples, 0)

    def support(values):
        bins = cv.threshold(np.uint8(values), 0, 1, cv.THRESH_OTSU)[1].ravel()
        if not bins.any() or bins.all():
            raise ValueError("No contrasting profile")
        return np.flatnonzero(bins)

    end = int(support(typical.mean(0))[-1]) + 1
    if end + pad // 3 >= typical.shape[1]:
        raise ValueError("No distinct end")
    width = int(np.ptp(support(typical[:, end + pad // 3 :].mean(1))))
    if not 2 <= width <= pad:
        raise ValueError("Unusable profile width")
    return end, width


def profile(gray, grid, shape):
    end, width = shape
    center = len(gray) // 2
    half = round(0.65 * width)
    outer = round(width)
    window = width | 1
    light = cv.blur(gray.astype("f"), (window, 1))
    idx = np.abs(np.arange(len(light)) - center)
    flank = light[(idx > half) & (idx <= outer)]
    if not len(flank) or gray.shape[1] <= end + window:
        return None
    if flank[:, :end].mean() < flank[:, -end:].mean():
        light = light[:, ::-1]
        if grid is not None:
            grid = grid[:, ::-1]
    start = end + window // 2
    stop = gray.shape[1] - window // 3
    body = light[center - half : center + half + 1, start:stop]
    return {
        "minimum": body.min(0),
        "mean": body.mean(0),
    }, None if grid is None else grid[:, start:stop]


def measure(views, shape):
    found = {}
    for gray, grid in views:
        result = profile(gray, grid, shape)
        if result is None:
            continue
        signals, coords = result
        for key, signal in signals.items():
            score = float(signal.max())
            if key not in found or score > found[key][0]:
                found[key] = (score, signal, coords)
    return found


def scores(found):
    return {key: found[key][0] if key in found else 0.0 for key in ("minimum", "mean")}


def outline(size, candidate, width, fraction=0.35):
    peak, signal, coords = candidate
    floor = float(np.percentile(signal, 10))
    selected = signal >= floor + fraction * (peak - floor)
    # Bridge short interruptions in the same bright surface.
    mask = cv.morphologyEx(
        np.uint8(selected[None, :]), cv.MORPH_CLOSE, np.ones((1, width), "B")
    )
    _, labels = cv.connectedComponents(mask)
    ids = np.flatnonzero(labels[0] == labels[0, signal.argmax()])
    center = len(coords) // 2
    half = round(0.75 * width)
    corners = coords[[center - half, center + half]][:, [ids[0], ids[-1]]].reshape(
        -1, 2
    )
    axis = coords[0, 1] - coords[0, 0]
    corners += axis * np.float32([-1, 1, -1, 1])[:, None] * (width / 2)
    return (
        cv.fillConvexPoly(
            np.zeros(size, "B"), cv.convexHull(np.int32(np.rint(corners))), 1
        )
        > 0
    )


def limits_from(cal):
    if not cal or any(
        not any(row[key] > 0 for row in cal) for key in ("minimum", "mean")
    ):
        raise ValueError("Missing normal profiles")
    return {key: max(row[key] for row in cal) for key in ("minimum", "mean")}


def choose(stats, limits, prior, mode="full"):
    if prior or mode == "before":
        return None
    key = "mean" if mode == "mean" else "minimum"
    if stats[key] <= limits[key]:
        return None
    return key, {"low": 0.2, "high": 0.5}.get(mode, 0.35)


def predict(model, shape, limits, im, prior):
    if prior.any():
        return prior
    found = measure(strips(model, im), shape)
    decision = choose(scores(found), limits, 0)
    if decision is None:
        return prior
    key, fraction = decision
    return outline(prior.shape, found[key], shape[1], fraction)
