"""Align substantial partial losses using the surviving shape and its extension."""

from .cut_shape import CutShape
from .site_route import discover_route
from .site_surface import fit_table

KEY = "0.15_1"


def select(size, area, fraction=0.2):
    return size > fraction * area


def inspect(train, val, photos, prior, seed):
    if discover_route(train, val)[0] != "stationary":
        yield from prior
        return
    model = CutShape.learn(train, val, fit_table(train, seed))
    for im, old in zip(photos, prior, strict=True):
        candidate = model.masks(im).get(KEY) if model is not None else None
        if candidate is not None and select(candidate.sum(), model.limits["area"]):
            yield candidate
        else:
            yield old
