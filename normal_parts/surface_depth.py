"""Learn the interior search region from healthy appearance and color loss."""

import numpy as np

from . import change_regions, interior_depth, interior_scales, surface_choice
from . import interior_flow as flow
from .surface_core import tones


def fit_images(train, valid, *, audit=False):
    if len(train) < 5 or not len(valid):
        return None
    areas = change_regions.stable(train)
    idx, _, _ = surface_choice.choose(train, areas, 42)
    if idx is None:
        return None
    mask = areas[idx]
    crop = flow.region(mask)
    part = mask[crop]
    margin = interior_scales.margin((im[crop] for im in train), part)
    if margin is None or margin <= 0:
        return None
    gates = [
        interior_depth.fit(train, valid, mask, margin, augment=augment)
        for augment in (True, False)
    ]
    return fit_shared(train, valid, mask, gates, audit=audit)


def fit_shared(train, valid, mask, gates, *, audit=False):
    crop = flow.region(mask)
    roi = mask[crop][::3, ::3]
    bank = np.concatenate(
        [tones(im[crop])[roi & gates[0](im[crop])] for im in train[::3]]
    )
    if len(bank) < 2:
        return None
    models = [flow.density.fit(bank, s) for s in flow.SEEDS]
    variants = [(gate, 11) for gate in gates]
    if audit:
        variants.insert(0, (gates[0], 7))
    checks = [
        interior_scales.detector(valid, mask, models, gate, features=tones, width=width)
        for gate, width in variants
    ]
    if any(check is None for check in checks):
        return None
    if audit:
        return lambda image: (
            check(image, np.zeros_like(mask, bool)) for check in checks
        )
    return interior_scales.cascade(checks)
