"""Recheck small warnings when the expected pair of lengths cannot be assigned."""

import cv2 as cv
import numpy as np

from . import site_joint_residue as residue
from .site_color_review import area_budget

METHODS = ("coincident", "unassigned", "thick_region", "template")


def footprint(pattern):
    _, foreground = cv.threshold(pattern, 0, 1, cv.THRESH_OTSU)
    return residue.hull(foreground.astype(bool))


def proposals(shape, area, direct, joint, limit, radius, template):
    size, mask = direct
    # The texture network samples every second pixel along both axes.
    if joint[1] is not None or size <= limit or not 0 < area < 2 * size:
        return {}
    full = cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    distance = cv.distanceTransform(mask.astype("B"), cv.DIST_L2, 5)
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    local = aligned = full
    if distance[y, x] > radius:
        disk = np.zeros(shape, "B")
        cv.circle(
            disk, (2 * int(x), 2 * int(y)), round(2 * float(distance[y, x])), 1, -1
        )
        local = disk > 0
        h, w = template.shape
        shift = np.float32([[1, 0, 2 * x - w // 2], [0, 1, 2 * y - h // 2]])
        aligned = cv.warpAffine(template.astype("B"), shift, shape[::-1]) > 0
    return {"unassigned": full, "thick_region": local, "template": aligned}


def extend(root, previous, inventory, captured):
    from localization_metrics import load_mask

    from .data import read

    result = {
        s: {key: list(rows["coincident"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captured:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    for s, (net, roi, limit, points) in captured.items():
        model, span = inventory[s]
        budget = area_budget(span)
        template = footprint(model.pattern)
        records = result[s]
        for i, (path, row, point) in enumerate(
            zip(paths, records["coincident"], points, strict=True)
        ):
            if not 0 < row[2] <= budget:
                continue
            image = read(path)
            direct, joint, _ = residue.measure(model, span, net, roi, image, point)
            shape = image.shape[:2]
            masks = proposals(
                shape, row[2], direct, joint, limit, model.population.radius, template
            )
            if not masks:
                continue
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in masks.items():
                records[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result
