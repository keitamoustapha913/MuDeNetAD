"""Reconcile local pixel evidence with widespread material changes."""

import numpy as np

from .site_print import prepare
from .tint import Tint
from .variant_residual import VariantResidual


def choose(
    area, ratios, shift, max_shift, tint, sizes, printed, noise, mode="balanced"
):
    if "faint" in tint:
        return "faint"
    if mode == "tint" or not area or "unrestricted" in tint:
        return None
    if shift > max_shift or any(score < 1 or motion > 1 for score, _, motion in ratios):
        return None
    peak = max(row[1] for row in ratios)
    if sizes and (peak <= 1 or tint):
        wide = sizes["wide"]
        if mode != "wide" and "tight" in sizes:
            tight = sizes["tight"]
            if wide > 2 * area or (tint and 2 * tight < max(area, wide)):
                return "tight"
        return "wide"
    if sizes or tint or mode == "pixel":
        return None
    if peak <= 1 and (mode == "clear" or area > noise):
        return "clear"
    if peak > 2 and printed and area > 2 * printed:
        return "print"
    return None


def inspect(train, val, photos, prior, seed):
    """Refine the masks produced by site_turn."""
    setup = prepare(train, val, seed)
    if setup is not None:
        model, ref, scores = setup
        surface = VariantResidual.learn(train, val, seed)
        if surface is not None:
            tint = Tint.learn(
                surface.template, surface.centers, surface.scales, model, val
            )
        else:
            tint = None
    for im, old in zip(photos, prior, strict=True):
        if setup is None or tint is None:
            yield old
            continue
        ratios, printed = model.predict(im)
        material = tint.masks(im)
        pixels = surface.masks(im)
        sizes = {k: int(m.sum()) for k, m in pixels.items() if m.any()}
        key = choose(
            old.sum(),
            ratios,
            scores([im])[0, 2],
            ref[:, 2].max(),
            material.keys(),
            sizes,
            printed.sum(),
            tint.limits["max"][0],
        )
        if key == "clear":
            yield np.zeros_like(old)
        elif key == "print":
            yield printed
        elif key == "faint":
            yield material[key]
        else:
            yield pixels.get(key, old)
