"""Predict attachment evidence inside a part using exterior trace rows as labels."""

from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn


def coordinates(frame, width):
    x, _, center, slope, height, _ = frame
    slope /= 10
    edge = x - round(width / 3) - abs(slope) * height * width * 5
    return edge, center, slope


def sample(side, frame, width):
    edge, center, slope = coordinates(frame, width)
    # A normalized grid at one third of the trace width per sample.
    unit = width / 9
    y, x = np.mgrid[-100:101, -90:0] * unit
    patch = cv.remap(
        side,
        (edge + x + slope * y).astype("f"),
        (center + y - x * slope).astype("f"),
        cv.INTER_LINEAR,
    )
    rows = np.arange(-99, 100, 3) * unit
    return (
        cv.resize(patch, (30, 67), interpolation=cv.INTER_AREA),
        rows - (frame[1] - center),
        abs(rows) < frame[4] * width * 5,
    )


def window(patches, dy, valid, width):
    """Use the longest run of columns distinguishing near and distant rows."""
    data = patches.astype("f")
    near = valid & (abs(dy) <= width * 2 / 3)
    far = valid & (abs(dy) >= 2 * width)
    if not near.any() or not far.any():
        return None
    diff = data[near].mean(0) - data[far].mean(0)
    score = np.linalg.norm(diff / data[valid].std(0).clip(1), axis=1)
    if score.max() == 0:
        return None
    flags = cv.threshold(np.uint8(255 * score / score.max()), 0, 1, cv.THRESH_OTSU)[
        1
    ].ravel()
    runs = np.flatnonzero(np.diff(np.r_[False, flags > 0, False])).reshape(-1, 2)
    if not len(runs):
        return None
    return max(runs, key=lambda r: r[1] - r[0])


def predict(patches, dy, valid, n, width, seed, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = (
            torch.tensor(
                patches.reshape(len(patches), patches.shape[1], -1), dtype=torch.float32
            )
            / 255
        )
        v = torch.tensor(valid[:n])
        y = torch.tensor(abs(dy[:n]) <= width * 2 / 3, dtype=torch.float32)
        net = nn.Sequential(
            nn.Conv1d(x.shape[2], 24, 3, padding=1),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            indices = torch.randint(n, (32,))
            logits = net(x[indices].transpose(1, 2))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[v[indices]], y[indices][v[indices]], pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return net.eval()(x.transpose(1, 2))[:, 0].numpy()


def place(side, frame, partner, width, columns):
    edge, center, slope = coordinates(frame, width)
    row = partner[1] - partner[2]
    left, right = (columns - 30) * width / 3
    x = np.array([left, right, right, left])
    y = row + np.array([-1, -1, 1, 1]) * width * 2 / 3
    points = np.column_stack([edge + x + slope * y, center + y - x * slope])
    patch = np.zeros(side.shape, "uint8")
    cv.fillConvexPoly(patch, np.rint(points).astype("int32"), 1)
    side[patch > 0] = True


def compare(train, val, test, axis, frames, width, baseline, seed):
    k = len(train) + len(val)
    examples = []
    ids = []
    for i, raw in enumerate(chain(train, val, test)):
        if i >= k and np.any(baseline[i - k]):
            continue
        if not np.isfinite(frames[i]).all():
            if i < k:
                return {}
            continue
        image = raw.swapaxes(0, 1) if axis else raw
        for j, side in enumerate((image, image[:, ::-1])):
            examples.append(sample(side, frames[i, j], width))
            ids.append((i, j))
    n = 2 * len(train)
    if n < 16 or k == len(train) or len(ids) == 2 * k:
        return {}
    patches, dy, valid = map(np.asarray, zip(*examples, strict=True))
    cols = window(patches[:n], dy[:n], valid[:n], width)
    if cols is None:
        return {}
    results = {}
    for name, data in (
        ("full", patches),
        ("selected", patches[:, :, cols[0] : cols[1]]),
    ):
        logits = predict(data, dy, valid, n, width, seed)
        confidence = np.where(valid, logits, -np.inf).max(1)
        limit = confidence[: 2 * k].min()
        changes = {}
        for index in np.flatnonzero(confidence < limit):
            i, j = ids[index]
            mask = changes.setdefault(i - k, np.zeros(test[i - k].shape[:2], bool))
            view = mask.T if axis else mask
            place(
                view[:, ::-1] if j else view,
                frames[i, j],
                frames[i, 1 - j],
                width,
                cols,
            )
        results[name] = changes
    return results
