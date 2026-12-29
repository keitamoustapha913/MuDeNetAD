"""Compare texture and color at the same relative depth inside repeated items."""

import cv2 as cv
import numpy as np
from scipy.linalg import eigh
from scipy.spatial import cKDTree

from . import site_interior_memory as interior
from . import site_part_inventory as inventory
from .site_cell_conservation import layout


def crops(images, cell, params):
    count, radius = params
    out = []
    frames = []
    for im in images:
        points = interior.centers(
            cv.resize(im, cell.shape[::-1], interpolation=cv.INTER_AREA),
            cell,
            count,
            radius,
        )
        if not points:
            out.append(np.zeros((count, 64, 64, 3), "B"))
            frames.extend([np.full((2, 3), np.nan, "f")] * count)
            continue
        cur = []
        for x, y, _ in points:
            rx, ry = np.array(im.shape[:2][::-1]) / np.array(cell.shape[::-1])
            frame = np.array(
                [
                    [rx * radius / 32, 0, rx * (x - radius)],
                    [0, ry * radius / 32, ry * (y - radius)],
                ],
                np.float32,
            )
            crop = cv.warpAffine(
                im, frame, (64, 64), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            cur.append(cv.GaussianBlur(crop, (3, 3), 0.65))
            frames.append(frame)
        out.append(cur)
    return np.array(out), np.array(frames).reshape(-1, count, 2, 3)


def describe(img):
    b, g, r = cv.split(img.astype("f"))
    a = np.dstack([0.25 * b + 0.5 * g + 0.25 * r, r - g, g - b])
    features = [a]
    for n in (3, 7, 15):
        avg = cv.blur(a, (n, n))
        std = np.sqrt(np.maximum(0, cv.blur(a * a, (n, n)) - avg**2))
        features.extend([a - avg, std])
    return np.dstack(features)[::2, ::2]


def descriptors(batch):
    return np.stack([describe(im) for im in batch.reshape(-1, 64, 64, 3)]).reshape(
        len(batch), batch.shape[1], 32, 32, -1
    )


def distances(train, query):
    y, x = np.indices((32, 32))
    pos = np.hypot(y - 16, x - 16)
    valid = pos <= 13

    def flatten(data):
        return data[:, :, valid].reshape(-1, data.shape[-1])

    std = flatten(train).std(0).clip(1)

    def encode(data):
        scale = np.tile(pos[valid], len(data) * data.shape[1])
        return np.column_stack([flatten(data) / std, scale])

    base = encode(train)
    # Search in the principal subspace and rescore candidates in the original space.
    axes = eigh(np.cov(base.T))[1][:, -8:]
    tree = cKDTree(base @ axes)

    def score(q):
        ids = tree.query(q @ axes, k=4, eps=0.5, workers=2)[1]
        return np.linalg.norm(base[ids] - q[:, None], axis=2).min(1)

    out = np.zeros(query.shape[:-1], "f")
    out[:, :, valid] = np.concatenate(
        [score(u) for u in np.array_split(encode(query), 24)]
    ).reshape(len(query), query.shape[1], -1)
    return out


def smooth(scores, width=3):
    return np.stack(
        [cv.blur(k, (width, width)) for k in scores.reshape(-1, 32, 32)]
    ).reshape(scores.shape)


def outline(scores, frames, limit, shape):
    mask = np.zeros(shape, "B")
    for s, frame in zip(scores, frames, strict=True):
        if s.max() <= limit:
            continue
        _, cc = cv.connectedComponents((s > limit * 0.5).astype("B"))
        pick = np.unique(cc[s > limit])
        fr = frame.copy()
        fr[:, :2] *= 2
        mask |= cv.warpAffine(np.isin(cc, pick).astype("B"), fr, shape[::-1])
    return mask > 0


def maps(images, group):
    train, val, _ = images
    cells = layout(group, train)
    if cells is None:
        return
    peaks = np.stack([inventory.peaks(im, group) for im in train])
    for cell in cells:
        params = inventory.scale(peaks, cell)
        if params is None:
            continue
        parts = [crops(batch, cell, params) for batch in images]
        if any(not np.isfinite(p[1]).all() for p in parts[:2]):
            continue
        data = [descriptors(p[0]) for p in parts]
        scores = distances(data[0], np.concatenate(data[1:]))
        yield scores[: len(val)], scores[len(val) :], parts[2][1]


def proposals(held, scores, frames, shape):
    """Compare local peaks and broader changes with the same scale on healthy items."""
    changes = {}
    for width in (1, 3, 5):
        limit = smooth(held, width).max()
        for i, (s, f) in enumerate(zip(smooth(scores, width), frames, strict=True)):
            if np.isfinite(f).all() and s.max() > limit:
                changes[i] = changes.get(i, False) | outline(s, f, limit, shape)
    return changes


def review(images, group):
    changes = {}
    for held, scores, frames in maps(images, group):
        for i, mask in proposals(held, scores, frames, images[2].shape[1:3]).items():
            changes[i] = changes.get(i, False) | mask
    return changes
