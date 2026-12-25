"""Inspect a learned connection in coordinates that follow its material."""

import cv2 as cv
import numpy as np

from .linked import sample_strip
from .strip import StripNet


def sample(pair, image):
    z, points = pair.locate(image)
    if len(points) != 2 or points[1, 0] - points[0, 0] < pair.gap_limit:
        return None
    item = pair.observe(z, points)
    mask = item.middle == item.kind + 1
    if not mask.any():
        return None
    patch = pair.align(image)[:, item.start : item.start + mask.shape[1]]
    color = np.median(patch[mask], 0)
    result = sample_strip(patch, mask, color, max(2, round(pair.density * 0.4)))
    if result is None:
        return None
    path, values = result
    return item.start, path, np.rint(values * 255).astype("uint8")


def samples(pair, images):
    return [row[2] for image in images if (row := sample(pair, image)) is not None]


def learn(pair, train, validation, seed):
    net = StripNet.learn(seed, samples(pair, train))
    if net is not None:
        net.calibrate(samples(pair, validation))
    return net


def predict(pair, net, image):
    row = sample(pair, image)
    if row is None:
        return None
    start, path, obs = row
    scores = np.zeros(pair.size[::-1], "f")
    if not net.localize(path, obs, scores[:, start : start + len(path)]):
        return None
    if pair.matrix is not None:
        scores = cv.warpAffine(
            scores,
            cv.invertAffineTransform(pair.matrix),
            image.shape[1::-1],
            flags=cv.INTER_NEAREST,
        )
    return scores > 0 if scores.any() else None
