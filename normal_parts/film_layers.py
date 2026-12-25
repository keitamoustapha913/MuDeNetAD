"""Generate transparent layers on clean component photographs."""

import cv2 as cv
import numpy as np


def strip(shape, row, rng):
    x, y, r = row
    theta = rng.uniform(0, np.pi)
    v, u = np.ogrid[: shape[0], : shape[1]]
    a = u - x
    b = v - y
    offset = rng.uniform(-0.25, 0.25) * r
    width = rng.uniform(0.35, 0.8) * r
    return (abs(a * np.sin(theta) - b * np.cos(theta) - offset) < width / 2) & (
        a * a + b * b < r * r
    )


def overlay(image, mask, opacity):
    alpha = cv.GaussianBlur(mask.astype("f"), (5, 5), 0.9)[..., None] * opacity
    return np.rint(image * (1 - alpha) + 230 * alpha).astype("B")


def blob(shape, row, rng):
    x, y, r = row
    theta = rng.uniform(0, np.pi)
    v, u = np.ogrid[: shape[0], : shape[1]]
    a = u - x - rng.uniform(-0.45, 0.45) * r
    b = v - y - rng.uniform(-0.45, 0.45) * r
    along = a * np.cos(theta) + b * np.sin(theta)
    across = b * np.cos(theta) - a * np.sin(theta)
    return (along / (r * rng.uniform(0.25, 0.75))) ** 2 + (
        across / (r * rng.uniform(0.15, 0.55))
    ) ** 2 < 1
