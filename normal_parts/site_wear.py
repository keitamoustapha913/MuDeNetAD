"""Recheck dim surfaces after learning two recurring elongated components."""

from . import mobile_wear as wear
from .mobile_extent import MobileExtent
from .site_route import discover_route


def inspect(train, val, photos, prior, seed):
    if discover_route(train, val)[0] != "mobile":
        yield from prior
        return
    model = MobileExtent.learn(train, val, seed)
    if model is None:
        yield from prior
        return

    rows = [wear.observe(model, im) for im in train]
    held = [wear.observe(model, im) for im in val]
    net, fg = wear.train(rows, seed)
    length = model.length.model
    cal = wear.calibrate(
        rows,
        [(row, wear.response(net, fg, row)) for row in held],
        fg,
        length.expected,
        length.tolerance,
    )
    for im, old in zip(photos, prior, strict=True):
        yield wear.predict(model, net, fg, cal, im, old)
