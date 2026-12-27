"""Cross-check learned connections against visible support bodies."""

import numpy as np

from .bridge import Bridge, ends, measure, polygon
from .site_support import boxes, thickness


def dimensions(im, cut):
    return [v[3] for v in boxes(im, cut)], ends(im, cut)


def learn(train, val, seed):
    model = Bridge.learn(train, val, seed)
    if model is None:
        return None
    offsets = []
    for im in train:
        body, color = dimensions(model.orient(im), model.cut)
        if len(body) == len(color) == 2:
            offsets.extend(np.subtract(body, [v[3] for v in color]))
    if len(offsets) < 1.6 * len(train):
        return None
    return (
        model,
        (min(offsets) - model.width / 2, max(offsets) + model.width / 2),
        max(thickness(im, (model.cut, model.axis)) for im in val),
    )


def outside(model, shape, color, points):
    mask = np.zeros(shape, "uint8")
    for j, ((x, y, w, h), v) in enumerate(zip(color, points, strict=True)):
        if y <= v <= y + h:
            continue
        edge = x if j else x + w
        a, b = sorted(
            [
                edge + (-1 if j else 1) * model.depth,
                edge + (1 if j else -1) * model.depth * 0.5,
            ]
        )
        polygon(mask, a, b, v, v, model.width)
    return mask.T > 0 if model.axis else mask > 0


def proposal(fit, image):
    model, (lo, hi), limit = fit
    im = model.orient(image)
    body, color = dimensions(im, model.cut)
    options = model.options(image)
    kind, mask = next(iter(options.items()), (None, None))
    if kind == "end":
        return kind, mask, len(body) == 1
    if len(color) != 2:
        return None, None, False
    ok = len(body) == 2 and all(lo <= b - v[3] <= hi for b, v in zip(body, color))
    if kind is not None:
        return kind, mask, ok
    link = measure(im, color, model.cut)
    if link is None or link[1] is None:
        return None, None, False
    mask = outside(model, im.shape[:2], color, link[1])
    return (
        ("outside" if mask.any() else "matched"),
        mask,
        ok and thickness(image, (model.cut, model.axis)) <= limit,
    )


def choose(kind, verified, prior, area, method="full"):
    if kind not in ("type", "end", "multiple", "position", "matched", "outside"):
        return False
    if method == "raw":
        return kind not in ("matched", "outside")
    if not verified:
        return False
    if kind in ("matched", "outside"):
        return method == "full" and prior > area
    if method == "sizes":
        return kind == "type"
    return True


def minimum(fit):
    return float(fit[0].heights.min() * fit[0].depth)


def inspect(train, val, photos, prior, seed):
    fit = learn(train, val, seed)
    if fit is None:
        yield from prior
        return
    for im, old in zip(photos, prior, strict=True):
        kind, mask, verified = proposal(fit, im)
        yield mask if choose(kind, verified, int(old.sum()), minimum(fit)) else old
