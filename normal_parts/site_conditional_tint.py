"""Find unusual color deviations relative to healthy pixels at the same brightness."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_chromatic_shift import quiet_colors


@dataclass
class Model:
    direction: np.ndarray
    center: np.ndarray
    highlight: float
    mean: np.ndarray
    scale: np.ndarray
    limit: float
    quiet: bool


def moments(pixels, center, direction):
    """Fill unobserved brightness levels by interpolating nearby healthy levels."""
    levels = cv.cvtColor(pixels[:, None, :], cv.COLOR_BGR2GRAY).ravel()
    values = (pixels - center) @ direction
    counts = np.bincount(levels, minlength=256)
    seen = np.flatnonzero(counts)

    def average(z):
        means = np.bincount(levels, z, minlength=256)[seen] / counts[seen]
        return np.interp(np.arange(256), seen, means)

    mean = average(values)
    scale = np.sqrt(np.maximum(average(values**2) - mean**2, 1))
    return mean.astype("f"), scale.astype("f")


def response(image, model):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    delta = cv.transform(image.astype("f") - model.center, model.direction[None])
    field = cv.blur(np.where(gray < model.highlight, delta, 0), (15, 15))
    return gray, delta, field


def fit(images, validation):
    if not len(images) or not len(validation):
        return None
    samples = np.concatenate([im[::8, ::8].reshape(-1, 3) for im in images]).astype("f")
    intensity = samples.mean(1)
    highlight = np.percentile(intensity, 95)
    base = samples[intensity <= highlight]
    if len(base) < 3:
        return None
    eigenvalues, axes = np.linalg.eigh(np.cov(base.T))
    if eigenvalues[1] <= 1e-8:
        return None
    direction = axes[:, 0].astype("f")
    center = base.mean(0)
    pixels = np.concatenate([im[::5, ::5].reshape(-1, 3) for im in images])
    mean, scale = moments(pixels, center, direction)
    model = Model(direction, center, highlight, mean, scale, 0.0, quiet_colors(images))
    model.limit = 1.25 * max(abs(response(im, model)[2]).max() for im in validation)
    return model


def propose(model, image, previous_area):
    if previous_area and not model.quiet:
        return None
    if previous_area > 0.03 * image.shape[0] * image.shape[1]:
        return None
    gray, delta, field = response(image, model)
    peak = field.flat[abs(field).argmax()]
    if abs(peak) <= model.limit:
        return None
    # Use the same sign for the seed and its boundary, independent of PCA orientation.
    sign = np.sign(peak)
    seed = field * sign > model.limit
    standardized = (delta - model.mean[gray]) * sign / model.scale[gray]
    local = cv.blur(standardized, (5, 5))
    threshold = np.clip(local[seed].max() / 4, 1.4, 6)
    _, labels = cv.connectedComponents(np.uint8(local > threshold))
    ids = np.unique(labels[seed])
    ids = ids[ids != 0]
    return np.isin(labels, ids) if len(ids) else None
