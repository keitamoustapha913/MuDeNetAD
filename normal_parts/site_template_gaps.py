"""Estimate gaps around automatically discovered compact parts at native scale."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_sector_completion as sectors
from . import site_template_completion as template


def locate(image, pattern, count):
    """Project the centers of the small template pixels back to the photo."""
    rows = template.locate(image, pattern, count)
    scale = np.array(image.shape[1::-1]) / [256, 192]
    rows[:, :2] = (rows[:, :2] + 0.5) * scale - 0.5
    return rows[:, [2, 0, 1]]


def profiles(image, points, radius):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return np.stack([sectors.radial(gray, x, y, radius) for _, x, y in points[:-1]])


@dataclass
class Model:
    pattern: np.ndarray
    count: int
    radius: int
    limits: tuple


def fit(images, validation, seeds=(42, 7), *, group=None):
    if not len(images) or not len(validation):
        return None
    if group is None:
        group = template.sets.discover(images)
    if group is None:
        return None
    pattern = template.template(group, images)
    if pattern is None:
        return None
    # Cover the template with a ten percent margin for the outer background.
    scale = np.mean(np.array(images[0].shape[1::-1]) / [256, 192])
    radius = round(0.55 * len(pattern) * scale)
    if radius < 1:
        return None

    def collect(batch):
        rows = np.stack([locate(im, pattern, group.count) for im in batch])
        views = np.stack(
            [profiles(im, p, radius) for im, p in zip(batch, rows, strict=True)]
        )
        return rows, views

    rows, train = collect(images)
    clean, val = collect(validation)
    if template.cutoff(clean[:, :, [1, 2, 0]]) is None:
        return None
    # Weak matches can be genuine parts with a large missing section.
    models = []
    for seed in seeds:
        limits = sectors.learn(train, val, rows, seed, surplus_quantile=0.90)
        if limits is None:
            return None
        models.append(Model(pattern, group.count, radius, limits))
    return models


def propose(model, image, previous_area):
    if previous_area > (2 * model.radius) ** 2:
        return None
    points = locate(image, model.pattern, model.count)
    x = profiles(image, points, model.radius)
    prob = sectors.score(model.limits[0], x[None])[0]
    options = sectors.predict(
        image.shape[:2],
        points,
        x,
        prob,
        model.limits,
        model.radius,
        previous_area=previous_area,
    )
    return options.get("deformation")
