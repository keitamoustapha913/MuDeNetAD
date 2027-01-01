"""Measure fine and coarse texture surprises at empty predictions."""

import cv2 as cv
import numpy as np

from normal_parts.data import read
from tile_expectation import colors


def features(image):
    signal = colors(image[None]).numpy()[0]
    yield "color", signal
    for sigma in (1, 4, 12):

        def blur(data, width=sigma):
            return cv.GaussianBlur(data, (0, 0), width)

        residual = signal - blur(signal)
        yield f"texture{sigma}", np.sqrt(blur(residual**2).clip(0))


def fit(paths):
    if len(paths) < 2:
        raise ValueError("Missing training examples")
    moments = {}
    for path in paths:
        for name, value in features(read(path)):
            if name not in moments:
                moments[name] = [
                    np.zeros_like(value, dtype=float),
                    np.zeros_like(value, dtype=float),
                ]
            total, squares = moments[name]
            total += value
            squares += np.square(value, dtype=float)
    stats = {}
    for name, (total, squares) in moments.items():
        center = total / len(paths)
        spread = np.sqrt((squares / len(paths) - center**2).clip(0))
        stats[name] = (center.astype("f"), spread.clip(1 / 255).astype("f"))
    return stats


def candidates(image, stats):
    for name, value in features(image):
        center, spread = stats[name]
        diff = abs(value - center) / spread
        for direction, field in [
            ("brightness", diff[..., 0]),
            ("chroma", diff[..., 1:].sum(-1)),
        ]:
            response = cv.GaussianBlur(field, (0, 0), 2)
            maxima = response == cv.dilate(response, np.ones((25, 25), "B"))
            y, x = np.nonzero(maxima)
            idx = np.argsort(-response[y, x], kind="stable")[:8]
            yield (
                name + "_" + direction,
                [
                    (int(i), int(j), float(response[i, j]))
                    for i, j in zip(y[idx], x[idx], strict=True)
                ],
            )
