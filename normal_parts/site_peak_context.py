"""Look for shadow-like damage with a second view of learned items."""

import cv2 as cv
import numpy as np

from . import site_item_injury as injury


def shadow(crop, rng):
    n = len(crop)
    m = np.zeros((n, n), "f")
    center = n / 2 + rng.uniform(-0.35, 0.35, 2) * n
    angle = rng.uniform(0, np.pi)
    v = np.array([np.cos(angle), np.sin(angle)])
    pts = (
        center
        + np.linspace(-1, 1, 13)[:, None] * rng.uniform(7, 33) * v
        + rng.normal(0, 1.3, (13, 2))
    )
    cv.polylines(m, [np.rint(pts).astype("i")], False, 1, int(rng.integers(1, 8)))
    alpha = cv.GaussianBlur(m, (9, 9), rng.uniform(0.4, 1.4))[..., None]
    return np.clip(
        crop * (1 - rng.uniform(0.25, 0.85) * alpha)
        + alpha * rng.normal(0, 6, (n, n, 1)),
        0,
        255,
    ).astype("B"), m


METHODS = ("item_injury", "relaxed_peak", "joint_strength", "peak_context")


def joint(pair):
    (a, first), (b, second) = map(injury.strongest, pair)
    obj, y, x = second
    local = cv.blur(pair[0][obj], (3, 3))[y, x]
    return a, min(b, float(local)), first, second


def mask(pair, index, points, radius, shape):
    obj, y, x = index
    layers = [scores[obj] for scores in pair]
    region = np.logical_or.reduce([z > cv.blur(z, (3, 3))[y, x] for z in layers])
    grown = cv.dilate(region.astype("B"), np.ones((3, 3), "B"))
    return injury.project(grown, points[obj], radius, shape)


def review(val, test, rows, radius, shape, truth):
    values = np.array([joint(pair)[:2] for pair in val])
    relaxed = np.median(values[:, 0])
    limit = values[:, 1].max()
    result = {key: list(rows) for key in METHODS}
    for i, (row, (points, pair)) in enumerate(zip(rows, test, strict=True)):
        if row[2]:
            continue
        a, score, first, second = joint(pair)
        candidates = {}
        if a > relaxed:
            candidates["relaxed_peak"] = mask((pair[0],), first, points, radius, shape)
        if score > limit:
            selected = mask(pair, second, points, radius, shape)
            candidates["joint_strength"] = selected
            if first == second:
                candidates["peak_context"] = selected
        if candidates:
            target = truth(i)
            for key, region in candidates.items():
                result[key][i] = (
                    *row[:2],
                    region.sum(),
                    row[3],
                    (region & target).sum(),
                )
    return result


def extend(root, previous, mixtures, models):
    from localization_metrics import load_mask

    from .data import load_normals, read
    from .site_crowd import locate

    result = {s: dict.fromkeys(METHODS, v["item_injury"]) for s, v in previous.items()}
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    shape = train.shape[1:3]

    def truth(i):
        p = paths[i]
        if p.parent.name == "good":
            return np.zeros(shape, bool)
        return load_mask(root, p.parent.name, p, shape)

    for seed, mix in mixtures.items():
        crowd = mix.crowd
        pts = locate(crowd.detector, train)
        bank = np.concatenate(
            [
                injury.crops(im, p, crowd.radius)
                for im, p in zip(train, pts, strict=True)
            ]
        )
        net = injury.fit(bank, seed, 400, corrupt=shadow)

        def samples(
            images,
            detector=crowd.detector,
            radius=crowd.radius,
            nets=(models[seed], net),
        ):
            for im in images:
                points = np.column_stack(detector.locate(im))
                items = injury.crops(im, points, radius)
                yield points, tuple(injury.fields(model, items) for model in nets)

        result[seed] = review(
            (pair for _, pair in samples(val)),
            samples(map(read, paths)),
            previous[seed]["item_injury"],
            crowd.radius,
            shape,
            truth,
        )
    return result
