"""Estimate local inventories inside regions with conserved moving material."""

import cv2 as cv
import numpy as np

from .site_balance import fit, measure, outline
from .site_density import regions
from .site_mix import describe


def discover(train, val):
    x = np.stack([describe(im) for im in train])
    y = np.stack([describe(im) for im in val])
    for mask in regions(x):
        for seed in (42, 7):
            ratio, _, _, (coherent, moving) = measure(
                fit(x, mask, seed), y, mask, len(y), statistics=True
            )
            if ratio < 2 or coherent < 0.02 or moving < 0.5:
                break
        else:
            yield outline(mask)


def small(im):
    return cv.resize(
        im, (224, round(im.shape[0] * 224 / im.shape[1])), interpolation=cv.INTER_AREA
    )


def color(im):
    return cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1]


def peaks(sat, mask, cut, radius=None):
    foreground = np.uint8((sat > cut) & mask)
    fg = cv.morphologyEx(foreground, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    d = cv.distanceTransform(fg, cv.DIST_L2, 5)
    y, x = np.ogrid[: d.shape[0], : d.shape[1]]
    result = []
    if radius is None:
        return d.max()
    while d.max() > 0.6 * radius:
        i, j = np.unravel_index(d.argmax(), d.shape)
        result.append((i, j))
        d[(y - i) ** 2 + (x - j) ** 2 < (1.45 * radius) ** 2] = 0
    return result


def prepare(train, region):
    mask = cv.resize(region, train[0].shape[:2][::-1]) > 0.5
    sat = [color(im) for im in train]
    cut = cv.threshold(np.stack([s[mask] for s in sat]), 0, 1, cv.THRESH_OTSU)[0]
    radius = np.median([peaks(s, mask, cut) for s in sat])
    return mask, cut, radius


def describe_objects(im, points, radius):
    scale = im.shape[1] / 224
    points = np.array(points) * scale
    radius *= scale
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    texture = np.dstack(
        [np.abs(gray - cv.blur(gray, (n, n))) for n in (3, 5, 9, 13, 19, 25)]
    )
    y, x = np.ogrid[: im.shape[0], : im.shape[1]]
    rows = []
    for i, j in points:
        area = (y - i) ** 2 + (x - j) ** 2 < (0.8 * radius) ** 2
        patch = im[area].astype("f")
        rgb = patch / patch.sum(1, keepdims=True).clip(1)
        z = np.column_stack([patch, rgb * 255, texture[area]])
        rows.append(np.percentile(z, [5, 25, 50, 75, 95], axis=0).flatten())
    return np.array(rows, dtype="f")


def assignments(x):
    from scipy.cluster.vq import kmeans2

    best = None
    for cols in (
        slice(None),
        slice(0, 3),
        slice(3, 6),
        slice(6, 12),
        slice(6, 9),
        slice(0, 6),
    ):
        v = x.reshape(*x.shape[:2], 5, 12)[:, :, :, cols].reshape(*x.shape[:2], -1)
        for k in range(2, min(6, x.shape[1]) + 1):
            _, idx = kmeans2(v.reshape(-1, v.shape[2]), k, minit="++", seed=42, iter=40)
            labels = idx.reshape(x.shape[:2])
            counts = np.eye(k, dtype=int)[labels].sum(1)
            freq, n = np.unique(counts, axis=0, return_counts=True)
            count = freq[n.argmax()]
            support = n.max() / len(x)
            if count.min() and (best is None or support > best[0]):
                best = support, labels, count
    return best


def learn(train, region):
    from collections import Counter

    original = train
    train = [small(im) for im in original]
    mask, cut, radius = prepare(train, region)
    if radius < 3:
        return None
    best = None
    for factor in [1, 0.9, 0.85, 0.8, 0.7]:
        pts = [peaks(color(im), mask, cut * factor, radius) for im in train]
        count, freq = Counter(map(len, pts)).most_common(1)[0]
        if (
            2 <= count <= 12
            and freq >= 0.95 * len(train)
            and (best is None or freq > best[0])
        ):
            best = freq, count, pts, cut * factor
    if best is None:
        return None
    _, count, pts, level = best
    complete = [(im, p) for im, p in zip(original, pts, strict=True) if len(p) == count]
    x = np.stack([describe_objects(im, p, radius) for im, p in complete])
    return mask, level, radius, np.array([p for _, p in complete]), x


def vacancy(mask, points, layouts, radius):
    from scipy.optimize import linear_sum_assignment

    if not len(points):
        return mask
    errors = np.linalg.norm(layouts[:, :, None] - np.array(points)[None, None], axis=-1)
    candidates = []
    for layout, d in zip(layouts, errors, strict=True):
        i, j = linear_sum_assignment(d)
        candidates.append((d[i, j].sum(), np.delete(layout, i, axis=0)))
    y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
    missing = np.zeros_like(mask, "f")
    for _, coords in sorted(candidates, key=lambda v: v[0])[:20]:
        for i, j in coords:
            missing += (y - i) ** 2 + (x - j) ** 2 < radius**2
    return (missing >= 5) & mask


def classifier(x, seed):
    import torch

    from .radial import TypeNet

    best = assignments(x)
    if best is None or best[0] < 0.6:
        return None
    support, labels, count = best
    center = x.mean((0, 1))
    scale = x.std((0, 1)).clip(1)
    with torch.random.fork_rng(devices=[]):
        net = TypeNet.learn((x - center) / scale, labels, count, seed)
    return net, center, scale, count, support


def predict(model, clf, im):
    import torch

    mask, cut, radius, layouts, _ = model
    points = peaks(color(small(im)), mask, cut, radius)
    count = layouts.shape[1]
    if len(points) < count:
        gap = vacancy(mask, points, layouts, radius)
        if not gap.any() or (color(small(im))[gap] > cut).mean() > 0.5:
            return "ok", None
        return "missing", gap
    if len(points) > count:
        return "extra", mask
    if clf is None:
        return "ok", None
    net, center, scale, expected, _ = clf
    x = describe_objects(im, points, radius)
    with torch.no_grad():
        kinds = net(torch.from_numpy((x - center) / scale)).argmax(1).numpy()
    counts = np.bincount(kinds, minlength=len(expected))
    if np.array_equal(counts, expected):
        return "ok", None
    y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
    area = np.zeros_like(mask)
    for (i, j), k in zip(points, kinds, strict=True):
        if counts[k] > expected[k]:
            area |= (y - i) ** 2 + (x - j) ** 2 < radius**2
    return ("uniform", mask) if counts.max() == count else ("type", area)


def calibrate(model, clf, val):
    return sum(predict(model, clf, im)[0] == "ok" for im in val) / len(val)


def accept(actions, rates, old_size, area):
    if actions[0] == "uniform" and old_size:
        return False
    if old_size > 1.2 * area or min(rates) < 0.9:
        return False
    return actions[0] == actions[1] and actions[0] in ("missing", "extra", "uniform")


def inspect(train, val, photos, prior):
    from .discovery import appearance_modes
    from .site_hide import describe as thumbnail
    from .site_route import discover_route

    if (
        discover_route(train, val)[0] != "spatial"
        or len(np.unique(appearance_modes(np.stack([thumbnail(im) for im in train]))))
        != 1
    ):
        return list(prior)
    masks = list(discover(train, val))
    if len(masks) != 1:
        return list(prior)
    model = learn(train, masks[0])
    if model is None:
        return list(prior)
    clfs = [classifier(model[-1], seed) for seed in (42, 7)]
    rates = [calibrate(model, c, val) for c in clfs]
    out = []
    for im, old in zip(photos, prior, strict=True):
        actions, proposals = zip(*(predict(model, c, im) for c in clfs), strict=True)
        area = (cv.resize(model[0].astype("f"), old.shape[::-1]) > 0.5).sum()
        if accept(actions, rates, old.sum(), area):
            out.append(cv.resize(proposals[0].astype("f"), old.shape[::-1]) > 0.5)
        else:
            out.append(old)
    return out
