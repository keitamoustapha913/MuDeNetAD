"""Revisit small, color-neutral warnings with missing endpoint evidence."""

from .color_distance import ColorCore
from .mobile_extent import locate
from .mobile_residue import MobileResidue
from .mobile_tip import MobileTip, choose, endpoints
from .site_route import discover_route


def select(stats, limit, tolerance, short, half, area, prior, color, method="both"):
    if not choose(stats, limit, tolerance, short, 0):
        return None
    if method == "blank" and prior:
        return None
    if method not in ("all", "color") and prior > area * (1 + tolerance / half):
        return None
    if method not in ("all", "local") and prior and color:
        return None
    return {"light": "light", "circle": "circle", "both_ends": "both"}.get(
        method, "box"
    )


def calibrate(model, train, val, seed):
    tip = MobileTip.fit([endpoints(model, im) for im in train], model.radius, seed)
    tip.calibrate((endpoints(model, im), locate(model.detector, im)) for im in val)
    return tip, ColorCore.learn(train, val)


def refine(model, fit, im, old):
    tip, colors = fit
    stats, opts = tip.measure(
        endpoints(model, im), locate(model.detector, im), old.shape
    )
    if not opts or colors is None:
        return old
    key = select(
        stats,
        tip.limit,
        tip.tolerance,
        tip.expected[0],
        tip.half_length,
        opts["box"].sum(),
        old.sum(),
        colors.masks(im)["quarter"].any(),
    )
    return opts.get(key, old)


def inspect(train, val, photos, prior, seed):
    model = (
        MobileResidue.learn(train, val, seed)
        if discover_route(train, val)[0] == "mobile"
        else None
    )
    if model is None:
        yield from prior
        return
    fit = calibrate(model, train, val, seed)
    for im, old in zip(photos, prior, strict=True):
        yield refine(model, fit, im, old)


def inspect_mobile(train, val, photos, prior, seed):
    """Apply the three mobile checks to the border-stage masks with one shared fit."""
    from . import site_metal, site_unexplained

    if discover_route(train, val)[0] != "mobile":
        yield from prior
        return
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        yield from prior
        return
    metal = site_metal.calibrate(model, train, val, seed)
    endpoint = calibrate(model, train, val, seed)
    for im, old in zip(photos, prior, strict=True):
        opts = model.options(im)
        key = site_unexplained.select(
            {k: int(m.sum()) for k, m in opts.items()}, int(old.sum())
        )
        warning = site_metal.refine(model, metal, im, opts.get(key, old))
        yield refine(model, endpoint, im, warning)
