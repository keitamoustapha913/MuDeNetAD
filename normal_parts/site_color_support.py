"""Use learned foreground support to distinguish surface marks from extra objects."""

import cv2 as cv
import numpy as np
import torch

from . import site_joint_residue as residue
from . import site_patch_palette as colors
from .site_color_review import area_budget

METHODS = ("contour_partner", "color_only", "surface", "supported", "enclosed")


@torch.no_grad()
def foreground(net, image):
    classifier, mean, std = net
    x = torch.from_numpy(residue.texture(image))
    return classifier((x - mean) / std).squeeze(-1).sigmoid().numpy() > 0.95


def outlines(patches, active, area):
    """Compare the color footprint with a single contiguous foreground object."""
    color = patches["coincident"]
    mark = color[::2, ::2]
    if not mark.any():
        return {}
    choices = {"color_only": color}
    if not (active & mark).any():
        fine = patches["fine_only"]
        if fine.any() and (fine & color).sum() > fine.sum() / 2 and fine.sum() < area:
            choices.update(surface=fine, supported=fine, enclosed=fine)
        return choices
    count, labels, stats, _ = cv.connectedComponentsWithStats(active.astype("B"))
    overlap = np.bincount(labels[mark], minlength=count)
    j = 1 + overlap[1:].argmax()
    size = stats[j, cv.CC_STAT_AREA]
    # Avoid growing a mark into a chain of touching objects.
    if overlap[j] <= size / 2 or not mark.sum() < size <= 2 * mark.sum():
        return choices
    full = (
        cv.resize(
            (labels == j).astype("B"), color.shape[::-1], interpolation=cv.INTER_NEAREST
        )
        > 0
    )
    union = color | full
    if union.sum() > area:
        choices.update(supported=union, enclosed=residue.hull(union))
    return choices


def extend(root, previous, inventory, captures, palette):
    from localization_metrics import load_mask

    from .data import read

    result = {
        s: {key: list(rows["contour_partner"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    banks, limits, _ = palette
    for s, (net, *_) in captures.items():
        budget = area_budget(inventory[s][1])
        for i, (path, row) in enumerate(
            zip(paths, result[s]["contour_partner"], strict=True)
        ):
            if not 0 < row[2] <= budget:
                continue
            image = read(path)
            patches = colors.proposals(
                colors.fields(banks, image), limits, {}, image.shape[:2]
            )
            if "coincident" not in patches:
                continue
            changes = outlines(patches, foreground(net, image), row[2])
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in changes.items():
                result[s][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
