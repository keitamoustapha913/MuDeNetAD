"""Learn local surface depressions and compare their responses with healthy peaks."""

import cv2 as cv
import numpy as np

from . import site_item_depth as depth
from . import site_item_injury as injury


def depression(crop, rng):
    n = len(crop)
    y, x = np.indices((n, n), dtype="f") - n / 2
    y -= rng.uniform(-0.29, 0.29) * n
    x -= rng.uniform(-0.29, 0.29) * n
    t = rng.uniform(0, 2 * np.pi)
    a, b = np.float32([np.cos(t), np.sin(t)])
    u = x * a + y * b
    v = -x * b + y * a
    length = rng.uniform(5, 19)
    width = rng.uniform(2, min(length, 8))
    v += cv.resize(
        rng.standard_normal((10, 10)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    ) * rng.uniform(0.35, 1.3)
    z = np.maximum(0, 1 - (u / length) ** 2 - (v / width) ** 2)
    mask = (z > 0).astype("f")
    dy, dx = np.indices((n, n), dtype="f")
    shift = z * np.sign(v) * rng.uniform(1, 7)
    moved = cv.remap(crop, dx - shift * b, dy + shift * a, cv.INTER_LINEAR).astype("f")
    # Two sides of a sloping depression have different brightness
    change = rng.uniform(22, 78) * (v / width) + rng.uniform(-65, 30)
    noise = rng.normal(0, rng.uniform(0, 13), (n, n)).astype("f")
    delta = (
        moved - crop + (change + noise)[..., None] + rng.uniform(-12, 12, 3).astype("f")
    )
    edit = cv.GaussianBlur(delta * mask[..., None], (7, 7), rng.uniform(0.45, 1.35))
    return np.clip(crop + edit, 0, 255).astype("B"), mask


def views(images, frames):
    out = []
    for im, fs in zip(images, frames, strict=True):
        for f in fs:
            if not np.isfinite(f).all():
                out.append(np.zeros((96, 96, 3), "B"))
                continue
            a = f.copy()
            a[:, :2] *= 2 / 3
            out.append(
                cv.warpAffine(
                    im, a, (96, 96), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
                )
            )
    return np.stack(out)


def fields(net, bank, count, diagonal=False):
    batches = []
    forward = cv.getRotationMatrix2D((47.5, 47.5), 45, 1)
    back = cv.getRotationMatrix2D((23.5, 23.5), -45, 1)
    for start in range(0, len(bank), 24):
        batch = bank[start : start + 24]
        if diagonal:
            batch = np.stack(
                [
                    cv.warpAffine(im, forward, (96, 96), borderMode=cv.BORDER_REFLECT)
                    for im in batch
                ]
            )
        scores = injury.fields(net, batch)
        if diagonal:
            scores = np.stack([cv.warpAffine(s, back, (48, 48)) for s in scores])
        batches.append(scores)
    return np.concatenate(batches).reshape(-1, count, 48, 48)


def peaks(scores, bank):
    rows = []
    indices = []
    for sample, crops in zip(
        scores, bank.reshape(*scores.shape[:2], 96, 96, 3), strict=True
    ):
        peak, (obj, y, x) = injury.strongest(sample)
        indices.append((obj, y, x))
        color = np.concatenate(
            [
                cv.getRectSubPix(crops[obj], (k, k), (float(2 * x), float(2 * y))).mean(
                    (0, 1)
                )
                for k in (7, 15, 31)
            ]
        )
        rows.append(np.r_[peak, color])
    return np.stack(rows), indices


def adjusted(train, query, rotated):
    """Discount positive responses that also occur on similar healthy surfaces."""
    scale = train[:, 1:].std(0).clip(1e-6)
    distances = np.linalg.norm(
        (query[:, None, 1:] - train[None, :, 1:]) / scale, axis=-1
    )
    ids = distances.argsort(1)[:, :3]
    penalty = np.maximum(train[ids, 0].max(1), 0)
    return np.column_stack([np.minimum(query[:, 0], rotated), query[:, 0] - penalty])


def outline(scores, index, frames, shape):
    obj, y, x = index
    s = scores[obj]
    cutoff = cv.blur(s, (3, 3))[y, x] - 4
    _, cc = cv.connectedComponents((s > cutoff).astype("B"))
    if not cc[y, x]:
        return np.zeros(shape, bool)
    # The synthetic target is a single depression. Join fragments within half
    # an item radius, leaving isolated marks and distant responses separate.
    component = cc == cc[y, x]
    radius = len(s) // 8
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    _, groups = cv.connectedComponents(cv.dilate((cc > 0).astype("B"), kernel))
    nearby = np.unique(cc[(cc > 0) & (groups == groups[y, x])])
    mask = component.astype("B")
    if len(nearby) > 1:
        points = cv.findNonZero(np.isin(cc, nearby).astype("B"))
        cv.fillConvexPoly(mask, cv.convexHull(points), 1)
    f = frames[obj].copy()
    f[:, :2] *= 4 / 3
    return cv.warpAffine(mask, f, shape[::-1]) > 0


def propose(net, banks, frames, shape):
    count = frames.shape[1]
    train = peaks(fields(net, banks[0], count), banks[0])[0]

    def inspect(bank):
        scores = fields(net, bank, count)
        query, indices = peaks(scores, bank)
        rotated = np.array(
            [injury.strongest(z)[0] for z in fields(net, bank, count, True)]
        )
        return adjusted(train, query, rotated), scores, indices

    limit = inspect(banks[1])[0].max(0)
    values, scores, indices = inspect(banks[2])
    result = {}
    for i in np.flatnonzero((values > limit).all(1)):
        if np.isfinite(frames[i]).all():
            mask = outline(scores[i], indices[i], frames[i], shape)
            if mask.any():
                result[i] = mask
    return result


def review(images, group):
    train = images[0]
    cells = depth.layout(group, train)
    if cells is None:
        return {}
    points = np.stack([depth.inventory.peaks(im, group) for im in train])
    changes = {}
    for cell in cells:
        params = depth.inventory.scale(points, cell)
        if params is None:
            continue
        frames = [depth.crops(batch, cell, params)[1] for batch in images]
        if any(not np.isfinite(f).all() for f in frames[:2]):
            continue
        banks = [views(batch, f) for batch, f in zip(images, frames, strict=True)]
        for j, seed in enumerate((42, 7)):
            net = injury.fit(banks[0], seed, corrupt=depression)
            proposals = propose(net, banks, frames[2], train.shape[1:3])
            for i, mask in proposals.items():
                changes[i, j] = changes.get((i, j), False) | mask
    return changes
