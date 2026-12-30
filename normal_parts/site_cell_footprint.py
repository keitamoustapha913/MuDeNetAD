"""Estimate the reachable area of repeated parts from learned foreground scores."""

import cv2 as cv
import numpy as np

POLICIES = ("supported", "observed", "hull", "expanded")


def outlines(train, cells):
    """Require comparable foreground amounts across all training compartments."""
    mass = np.array([np.median(train[:, cell].sum(1)) for cell in cells])
    if mass.min() < 1 or mass.max() > 1.5 * mass.min():
        return None
    observed = train.sum(0) > 0.5
    hull = np.zeros_like(observed, "B")
    for cell in cells:
        points = cv.findNonZero(np.uint8(cell & observed))
        if points is None or len(points) < 3:
            return None
        cv.fillConvexPoly(hull, cv.convexHull(points), 1)
    expanded = cv.dilate(hull, np.ones((3, 3), "B"))
    return np.stack([observed, hull > 0, expanded > 0])


def refine(train, cells, warnings):
    """Restrict only warnings that contain a whole compartment."""
    selected = np.zeros(len(warnings), bool)
    for cell in cells:
        if cell.any():
            selected |= warnings[:, cell].all(1)
    empty = np.zeros((len(warnings), len(POLICIES) - 1, *warnings.shape[1:]), bool)
    if selected.any():
        masks = outlines(train, cells)
        if masks is not None:
            empty[selected] = warnings[selected, None] & masks
    return empty
