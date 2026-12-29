"""Reconsider local mobile-part warnings when two color scales agree."""

import numpy as np

from . import site_patch_palette as colors

METHODS = (
    "completed",
    "scrambled",
    "held_out",
    "pooled_patch",
    "expanded",
    "coincident",
)


def area_budget(span):
    # paired_direction.sample takes full views at strides 2 and 1.
    scale, patterns = span.dense[-2:]
    return sum(np.count_nonzero(m) for m in patterns) * 2 * (scale / 20) ** 2


def review(image, banks, limits, nets):
    field = colors.fields(banks, image)
    return colors.proposals(field, 2 * np.asarray(limits), nets, image.shape[:2])


def extend(root, previous, inventory, palette):
    from localization_metrics import load_mask

    from .data import read

    result = {
        s: {key: list(rows["completed"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not inventory:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    banks, limits, nets = palette
    for seed, (_, span) in inventory.items():
        budget = area_budget(span)
        records = result[seed]
        for i, (path, row) in enumerate(zip(paths, records["completed"], strict=True)):
            if not 0 < row[2] <= budget:
                continue
            image = read(path)
            masks = review(image, banks, limits, nets[seed])
            if "coincident" not in masks:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in masks.items():
                if key in METHODS[1:] and mask.any():
                    records[key][i] = (
                        *row[:2],
                        mask.sum(),
                        row[3],
                        (mask & target).sum(),
                    )
    return result
