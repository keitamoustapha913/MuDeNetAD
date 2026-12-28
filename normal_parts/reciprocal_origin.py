"""Express part masks relative to the visible connection before predicting a partner."""

import cv2 as cv
import numpy as np


def horizontal(grid, masks):
    """Estimate the low-chroma side of each normal part in grid coordinates."""
    w = masks.shape[3]
    c = grid.max(3) - grid.min(3)
    halves = np.stack([c[:, :, :w], c[:, :, ::-1][:, :, :w]], 1)
    weights = (1 - halves / 255) * masks
    return (weights * np.arange(w)).sum((2, 3)) / weights.sum((2, 3)).clip(1)


def tip(image, direction, width):
    """Measure an exposed endpoint from outside inward on an empty side."""
    side = image[:, : image.shape[1] // 2].astype("f")
    if side.shape[1] < 2 * width:
        return None
    side -= side.mean(2, keepdims=True)
    response = side @ direction
    peak = np.median(response[:, -round(6 * width) :].max(0))
    if peak <= 0:
        return None
    active = response > peak / 2
    valid = np.flatnonzero(active.sum(0) >= max(1, round(width / 3)))
    if not len(valid):
        return None
    x = valid[0]
    y = np.where(active[:, x : x + round(2 * width)])[0]
    return np.array([x, y.mean()])


def translate(masks, origins, inverse=False):
    h, w = masks.shape[2:]
    shifts = (np.array([(w - 1) / 2, (h - 1) / 2]) - origins) * (-1 if inverse else 1)
    result = np.empty(masks.shape, dtype="f")
    for index in np.ndindex(masks.shape[:2]):
        dx, dy = shifts[index]
        result[index] = cv.warpAffine(
            masks[index].astype("f"), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h)
        )
    return result


def aligned(grid, masks, frames, colors, width, photos, axis, n, k, alerts):
    """Use a visible attachment for intact parts and the free tip for an absent one."""
    shape = photos[0].shape[:2]
    h, w = shape[::-1] if axis else shape
    scale = np.array([w / grid.shape[2], h / grid.shape[1]])
    origins = np.stack(
        [horizontal(grid, masks), (frames[:, :, 1] + 0.5) / scale[1] - 0.5], 2
    )
    training = np.flatnonzero(
        np.isfinite(origins[:n]).all((1, 2)) & masks[:n].any((2, 3)).all(1)
    )
    missing = ~masks[k:].any((2, 3))
    selected = []
    for i in np.flatnonzero(alerts & (missing.sum(1) == 1)):
        j = int(missing[i, 1])
        im = photos[i].swapaxes(0, 1) if axis else photos[i]
        end = tip(im[:, ::-1] if j else im, colors[k + i], width)
        if end is None or not np.isfinite(origins[k + i, 1 - j]).all():
            continue
        origins[k + i, j] = (end + 0.5) / scale - 0.5
        selected.append(i)
    if len(training) < 8 or not selected:
        return None
    selected = np.asarray(selected)
    return (
        translate(masks[training], origins[training]),
        translate(masks[k + selected], origins[k + selected]),
        origins[k + selected],
        selected,
        missing[selected],
    )
