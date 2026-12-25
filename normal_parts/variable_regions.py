"""Discover regions of recurring, variable material from normal photographs."""

import cv2 as cv
import numpy as np

from .landmark_support import CenterColor, field


def variation_seeds(images, width):
    """Identify locations with unusually high variation across normal examples."""
    spread = images.std(0, dtype="f").mean(2)
    variation = cv.blur(spread, (width, width))
    _, active = cv.threshold(np.uint8(variation), 0, 1, cv.THRESH_OTSU)
    return np.argwhere(active)[:, ::-1]


def occupancy(table, images, width):
    """Retain colors more common at changing locations than at random ones."""
    count = np.zeros(images[0].shape[:2], "f")
    for image in images:
        count += field(table, image) > 0.5
    average = cv.blur(count / len(images), (width, width))
    _, mask = cv.threshold(np.uint8(average * 255), 0, 1, cv.THRESH_OTSU)
    return mask


def regions(images, inventory, seed):
    if not inventory.fixed:
        return None
    stride = max(2, len(images) // 70)
    sample = images[::stride]
    if len(sample) < 16:
        return None
    width = max(3, round(max(images.shape[1:3]) / 42) | 1)
    points = variation_seeds(sample, width)
    minimum = np.pi * inventory.radius**2
    if len(points) < minimum:
        return None
    net = CenterColor.learn(sample, [points] * len(sample), 0, seed)
    table = net.table()
    mask = occupancy(table, sample, width)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    parts = [labels == i for i in range(1, len(stats)) if stats[i, 4] > minimum]
    if len(parts) < 2:
        return None
    x, y = inventory.centers.astype(int).T
    # Require coverage of the original recurring landmarks and at least
    # one additional region that the point detector cannot explain.
    if not np.logical_or.reduce(parts)[y, x].all() or all(m[y, x].any() for m in parts):
        return None
    hold = occupancy(table, images[1::stride], width)
    if any(hold[m].mean() < 0.9 for m in parts):
        return None
    return parts
