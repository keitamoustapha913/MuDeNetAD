"""Learn recurring color groups inside confident texture regions."""

import cv2 as cv
import numpy as np

from . import site_material_mixture as mixture
from . import site_material_presence as presence
from . import site_texture_regions as texture
from .site_contrast_inventory import read

POLICIES = ("visible", "tails", "neural", "items", "neural_items", "surplus")


def missing(hues, region, n, m, seed):
    mask = (
        cv.resize(region.astype("B"), hues.shape[:0:-1], interpolation=cv.INTER_NEAREST)
        > 0
    )
    values = hues[:, mask]
    h = n + m
    reference = presence.reference(hues[:n], hues[n:h], mask)
    direct = [presence.missing(row, *reference) for row in values[h:]]
    angles = values.astype("f") * (np.pi / 90)
    pairs = np.stack([np.cos(angles), np.sin(angles)], -1)
    net = mixture.fit(pairs[:n], seed)
    proportions = mixture.fractions(net, pairs, np.ones_like(values, "f"))
    cutoff = mixture.limits(proportions[:n], proportions[n:h])
    learned = (proportions[h:] < cutoff).any(1)
    return np.stack([direct, learned], 1)


def proposals(flags, regions, material, items, surplus=None):
    """Keep texture failures intact and compare ingredient and item priorities."""
    outlines = (flags[..., None, None] & regions).any(2).repeat(2, 2).repeat(2, 3)
    direct, learned = outlines.transpose(1, 0, 2, 3)
    combined = np.where(items.any((1, 2))[:, None, None], items, learned)
    reviewed = (
        combined
        if surplus is None
        else np.where(surplus.any((1, 2))[:, None, None], surplus, combined)
    )
    candidates = np.stack([direct, learned, items, combined, reviewed], 1)
    candidates[material.any((1, 2))] = False
    return candidates


def compare(
    root, train, val, test, material, items, seed, surplus=None, concentrated=True
):
    regions = texture.discover(train) if concentrated else None
    if regions is None:
        return np.zeros((len(test), len(POLICIES) - 1, 128, 128), bool)
    paths = (
        sorted(root.glob("train/good/*.png"))
        + sorted(root.glob("validation/good/*.png"))
        + sorted(root.glob("test/*/*.png"))
    )
    hues = np.stack([presence.hue(read(p)) for p in paths])
    flags = np.stack([missing(hues, r, len(train), len(val), seed) for r in regions], 2)
    return proposals(flags, regions, material, items, surplus)
