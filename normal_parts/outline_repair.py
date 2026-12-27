"""Estimate a missing contour from adjacent intact edges of normal silhouettes."""

import cv2 as cv
import numpy as np

from .mobile_boundary import merge
from .outline_completion import gray
from .stable_outline import local_gaps


def axes(a):
    return (a, a[::-1], a.T, a.T[::-1])


def contour(view, prior):
    typical = int(np.argmax(prior.mean(1) > 0.5))
    y = view.argmax(0)
    return typical, y


def neighbors(y, typical, first, last):
    sides = []
    x = np.arange(len(y))
    for d in (first - x, x - last):
        ids = np.flatnonzero((d >= 10) & (d < 38) & (abs(y - typical) < 18))
        if len(ids) > 5:
            sides.append((np.median(ids), np.median(y[ids])))
    return sides


def features(sides, typical, first, last):
    left, right = sides[0][1] - typical, sides[-1][1] - typical
    width = (last - first) / 100
    return np.array([1.0, left, right, width, width * left, width * right])


def kind(sides, first):
    if len(sides) == 2:
        return "both"
    return "left" if sides[0][0] < first else "right"


def segments(images, prior, threshold, seed):
    rng = np.random.default_rng(seed)
    for im in images:
        for v, p in zip(axes(gray(im) > threshold), axes(prior), strict=True):
            typical, y = contour(v, p)
            if not typical:
                continue
            inside = np.flatnonzero(p.any(0))
            lo, hi = inside[0], inside[-1]
            if hi - lo < 40:
                continue
            for j in range(8):
                width = int(rng.integers(16, min(hi - lo, 200)))
                first = int(rng.integers(lo, hi - width))
                if j < 2:
                    first = lo if j == 0 else hi - width
                last = first + width
                sides = neighbors(y, typical, first, last)
                if not sides:
                    continue
                target = y[np.rint(np.linspace(first, last, 5)).astype(int)] - typical
                if np.max(abs(target)) >= 18:
                    continue
                line = (
                    np.interp(np.linspace(first, last, 5), *zip(*sides, strict=True))
                    - typical
                )
                yield (
                    kind(sides, first),
                    features(sides, typical, first, last),
                    target,
                    line,
                )


def fit(train, prior, threshold, seed):
    groups = {}
    for name, x, y, _ in segments(train, prior, threshold, seed):
        groups.setdefault(name, []).append((x, y))
    weights = {}
    for name, pairs in groups.items():
        x, y = map(np.stack, zip(*pairs, strict=True))
        weights[name] = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    return weights


def envelope(obs, prior, local, weights):
    region = np.ones_like(obs)
    touched = False
    for v, p, gap, z in zip(
        axes(obs), axes(prior), axes(local), axes(region), strict=True
    ):
        typical, y = contour(v, p)
        if not typical:
            continue
        near = np.flatnonzero(gap[: typical + 20].any(0))
        if not len(near):
            continue
        first, last = near[0], near[-1]
        sides = neighbors(y, typical, first, last)
        if not sides:
            continue
        x = np.arange(len(y))
        name = kind(sides, first)
        if name in weights and last > first:
            predicted = features(sides, typical, first, last) @ weights[name] + typical
            line = np.interp(x, np.linspace(first, last, 5), predicted)
        else:
            line = np.interp(x, *zip(*sides, strict=True))
        z[:] &= np.arange(len(v))[:, None] >= line[None, :]
        touched = True
    return region, touched


def dilate(a, r):
    return cv.dilate(np.uint8(a), np.ones((2 * r + 1,) * 2, "B")) > 0


def follow(loc, active):
    n, labels = cv.connectedComponents(np.uint8(active))
    keep = np.bincount(labels[loc], minlength=n) > 0
    keep[0] = False
    return keep[labels]


def options(obs, prior, local, field, weights):
    out = {}
    for name, model in [("linear", {}), ("learned", weights)]:
        if name == "learned" and not weights:
            continue
        region, touched = envelope(obs, prior, local, model)
        core = follow(local, ~obs & region & dilate(local, 40))
        for r in (2, 3):
            out[name + str(r)] = merge(dilate(core, r + 1), field) & region
        out[name + "plain"] = dilate(core, 2) & region
    out["fixed"] = merge(dilate(local, 3), field)
    return touched, out


def measure(model, weights, im):
    labels, scores = model.outline.fields(im)["learned"]
    local = local_gaps(labels, scores, model.local)
    if not local.any():
        return False, {}
    field = model.boundary.response(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
    prior = cv.resize(model.outline.prior, local.shape[::-1]) > 0.5
    return options(gray(im) > model.outline.threshold, prior, local, field, weights)


def choose(sizes, touched, prior, mode="full"):
    if not prior or not sizes or mode == "before":
        return None
    size = sizes["linear3"]
    if mode != "unguarded" and max(size, prior) > 1.5 * min(size, prior):
        return None
    if mode == "edge" and not touched:
        return None
    return "linear3" if mode in ("full", "unguarded", "edge") else mode


def predict(model, im, prior):
    if not prior.any():
        return prior
    touched, opts = measure(model, {}, im)
    key = choose({k: int(v.sum()) for k, v in opts.items()}, touched, int(prior.sum()))
    return opts.get(key, prior)
