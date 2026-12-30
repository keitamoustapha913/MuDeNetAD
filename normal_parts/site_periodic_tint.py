"""Refine dim color changes that repeat at a learned surface pitch."""

import cv2 as cv
import numpy as np
from scipy.fft import rfft2

from .data import load_normals, read

POLICIES = ("unexpected_texture", "color_span", "dim_color_span")


def color(im, channel):
    a, b, c = cv.split(np.roll(im, -int(channel), axis=-1).astype("f"))
    return 2 * a - b - c


def peak(im, box, ceiling, channel):
    """Pool Fourier amplitude over adjacent patches at a common orientation."""
    x, y, w, h = box
    yy, xx = np.mgrid[y + 16 : y + h - 16 : 6, x + 16 : x + w - 16 : 6]
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    keep = cv.dilate(gray, np.ones((23, 23), "B"))[yy, xx] < ceiling
    if not keep.any():
        return None
    z = color(im, channel)
    detail = z - cv.GaussianBlur(z, (15, 15), 3)
    patches = np.lib.stride_tricks.sliding_window_view(detail, (32, 32))[
        yy[keep] - 16, xx[keep] - 16
    ]
    window = np.hanning(32).astype("f")
    fy, fx = np.mgrid[-16:16, 0:17]
    radius = np.hypot(fx, fy)
    band = (radius >= 4) & (radius <= 9)
    grid = np.zeros((*keep.shape, band.sum()), "f")
    grid[keep] = abs(rfft2(patches * np.outer(window, window))[:, fy[band], fx[band]])
    pooled = cv.blur(grid, (5, 5), borderType=cv.BORDER_CONSTANT)
    j, k, l = np.unravel_index(pooled.argmax(), pooled.shape)
    return (
        pooled[j, k, l],
        np.array([xx[j, k], yy[j, k]]),
        np.array([fx[band][l], fy[band][l]]),
    )


def outline(grid, shape, active):
    center = len(active) // 2
    if not active[center]:
        return None
    low = np.flatnonzero(~active)
    start = max(low[low < center], default=-1) + 1
    end = min(low[low > center], default=len(active)) - 1
    if end <= start:
        return None
    corners = grid[[10, 34, 34, 10], [start, start, end, end]]
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(corners).astype("i"), 1) > 0


def predict(im, record, limit, channel, lag, brightness, unit):
    if record is None:
        return None, None
    score, center, frequency = record
    norm = np.linalg.norm(frequency)
    scale = unit / 23
    if score <= limit or abs(norm - 32 / (lag * scale)) > 1:
        return None, None
    axis = frequency / norm
    d, t = np.mgrid[-22:23, -80:81]
    grid = (
        center + scale * (axis * t[..., None] + axis[::-1] * [1, -1] * d[..., None])
    ).astype("f")
    core = cv.remap(im, grid, None, cv.INTER_LINEAR)[12:33]

    def smooth(x):
        return cv.blur(x[None], (9, 1))[0]

    chrom = smooth(color(core, channel).mean(0))
    light = smooth(core.mean((0, 2)).astype("f"))
    active = chrom > chrom[len(chrom) // 2] * 0.5
    return tuple(
        outline(grid, im.shape[:2], v) for v in (active, active & (light < brightness))
    )


def inspect(root, paths, areas, reviewer, reference):
    if not reference:
        return
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    roi = reviewer.roi.repeat(2, 0).repeat(2, 1)[: train.shape[1], : train.shape[2]]
    box = cv.boundingRect(roi.astype("B"))
    support = roi[::4, ::4]
    if min(box[2:]) < 64 or not support.any():
        return
    pixels = np.concatenate([im[::4, ::4][support] for im in train])
    channel = np.bincount(pixels.argmax(1), minlength=3).argmin()
    ceiling = np.percentile(cv.cvtColor(pixels[:, None], cv.COLOR_BGR2GRAY), 98)

    def measure(im):
        return peak(im, box, ceiling, channel)

    limit = max(
        (
            row[0]
            for group in (train, validation)
            for im in group
            if (row := measure(im)) is not None
        ),
        default=np.inf,
    )
    for path, area in zip(paths, areas, strict=True):
        if not area:
            yield None, None
            continue
        im = read(path)
        yield predict(im, measure(im), limit, channel, *reference, reviewer.unit)
