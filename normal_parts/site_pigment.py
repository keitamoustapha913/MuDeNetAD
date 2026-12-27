"""Estimate how much of a tinted region was missed from synthetic normal crops."""

import cv2 as cv
import numpy as np

from .colour_support import code
from .remnant import largest

RADII = (0, 1, 2, 4, 6)


def variants(mask):
    return [
        cv.dilate(np.uint8(mask), np.ones((2 * r + 1,) * 2, "B")) > 0 for r in RADII
    ]


def features(field, mask):
    v = field[mask]
    return np.array(
        [
            np.mean(v > 2),
            np.mean(v > 0),
            np.log1p(np.maximum(0, v.mean())),
            np.log1p(v.max()),
            np.log(len(v)),
        ]
    )


def simulate(images, table, seed, steps=2500):
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(steps):
        im = images[rng.integers(len(images))]
        y, x = [rng.integers(0, n - 96 + 1) for n in im.shape[:2]]
        patch = im[y : y + 96, x : x + 96].astype("f")
        target = np.zeros((96, 96), "B")
        axes = tuple(map(int, rng.integers(5, 40, 2)))
        cv.ellipse(target, (48, 48), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        alpha = cv.GaussianBlur(target.astype("f"), (0, 0), rng.uniform(0.5, 4))
        shift = rng.normal(size=3)
        shift = shift / np.linalg.norm(shift) * rng.uniform(12, 100)
        changed = np.uint8(np.clip(patch + alpha[:, :, None] * shift, 0, 255))
        field = table[code(changed)]
        mask = largest(
            cv.morphologyEx(np.uint8(field > 2), cv.MORPH_CLOSE, np.ones((7, 7), "B"))
            > 0
        )
        if mask.sum() < 16:
            continue
        scores = [
            2 * (target & m).sum() / (target.sum() + m.sum()) for m in variants(mask)
        ]
        bank.append((features(field, mask), scores))
    if not bank:
        raise ValueError("Missing synthetic colour regions")
    x, y = map(np.stack, zip(*bank, strict=True))
    return x, y, np.maximum(x.std(0), 1e-6)


def estimate(bank, field, mask):
    x, y, scale = bank
    distances = np.linalg.norm((x - features(field, mask)) / scale, axis=1)
    return y[distances.argsort()[: int(np.sqrt(len(x)))]].mean(0)


def choose(scores, sizes, limit, prior, method="learned"):
    if sizes[0] <= 2 * limit:
        return None
    best = int(np.argmax(scores))
    if method == "unconditional":
        return best
    if prior > sizes[-1]:
        return best if method == "learned" and scores[0] > scores[-1] else None
    if method == "fixed":
        return 2
    if method == "raw":
        return 0
    if method == "bounded":
        return best
    if method != "learned":
        raise ValueError(method)
    if best and sizes[best] < prior:
        return next(i for i, size in enumerate(sizes) if size >= prior)
    return best


def predict(image, prior, model, bank, seed):
    s = str(seed)
    mask = model.options(image)[s]
    if mask.sum() <= 2 * model.limits[s]:
        return prior
    opts = variants(mask)
    scores = estimate(bank, model.tables[s][code(image)], mask)
    index = choose(
        scores, [int(m.sum()) for m in opts], model.limits[s], int(prior.sum())
    )
    return prior if index is None else opts[index]


def inspect(train, val, photos, prior, seed):
    from .colour_support import Support
    from .site_route import discover_route

    if discover_route(train, val)[0] != "mobile":
        yield from prior
        return
    model = Support(train, val, seeds=(seed,))
    bank = simulate(train, model.tables[str(seed)], seed)
    for image, old in zip(photos, prior, strict=True):
        yield predict(image, old, model, bank, seed)
