"""Measure changes in the local appearance of recurring elongated components."""

import cv2 as cv
import numpy as np

from .paired_extent import adjust, lengths


def extract(axis, image, row):
    views, grid = axis.rank.observe(image, row, axis.pose.radius, axis.bounds[0])
    sizes = lengths(axis.endpoint, views[None])[0]
    corrected = adjust(views, grid, sizes)
    dense = np.empty((2, 49, 211, 2), "f")
    dense[:, :, ::2] = corrected
    dense[:, :, 1::2] = (corrected[:, :, :-1] + corrected[:, :, 1:]) / 2
    crops = np.stack([cv.remap(image, g, None, cv.INTER_LINEAR) for g in dense])
    return sizes, crops, dense


def codes(crop, period):
    b, g, r = cv.split(crop.astype("f"))
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")

    def avg(a):
        return cv.blur(a, (15, 7))

    high = gray - cv.blur(gray, (7, 1))
    mean = avg(gray)
    sigma = np.sqrt((avg(high * high)).clip(0))
    return np.dstack(
        [
            mean,
            avg(b - g),
            avg(g - r),
            sigma,
            avg(abs(cv.Sobel(gray, cv.CV_32F, 0, 1))),
            avg(abs(cv.Sobel(gray, cv.CV_32F, 1, 0))),
            *[
                avg(high * np.roll(high, max(1, round(i * period / 4)), axis=1))
                / (sigma**2 + 25)
                for i in range(1, 9)
            ],
        ]
    )


def valid(axis, sizes):
    return abs(np.sort(sizes) - axis.expected).max() <= axis.tolerance


def learn_period(axis, examples):
    x, y, _, h = axis.bounds
    tiles = np.stack(
        [
            cv.cvtColor(im, cv.COLOR_BGR2GRAY)[y : y + h, 2 * x // 3 : 2 * x - 5]
            for sizes, c in examples
            if valid(axis, sizes)
            for im in c
        ]
    )
    centered = tiles - tiles.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(centered * np.hanning(tiles.shape[-1]), n=128)).mean(
        (0, 1)
    )
    return max(2, round(128 / (spec[10:].argmax() + 10)))


def zone(axis, size):
    _, y, _, h = axis.bounds
    start = 2 * h + 6
    end = max(start, min(2 * int(size) - 5, 211))
    return np.s_[y : y + h, start:end]


def fit_density(axis, tr, seed):
    from .patch_density import PatchDensity

    period = learn_period(axis, tr)
    examples = np.concatenate(
        [
            codes(c, period)[zone(axis, n)][::2, ::2].reshape(-1, 14)
            for sizes, ims in tr
            if valid(axis, sizes)
            for n, c in zip(sizes, ims, strict=True)
        ]
    )
    return period, PatchDensity.fit_samples(examples, seed)


def fields(axis, model, sizes, crops):
    import torch

    period, net = model
    with torch.no_grad():
        result = []
        for n, c in zip(sizes, crops, strict=True):
            z = codes(c, period)[zone(axis, n)]
            x = torch.from_numpy((z - net.mean) / net.scale)
            result.append(net.model(x).numpy())
    return result
