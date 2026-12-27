"""Check inventory, missing arcs and deformed local surfaces in mobile collections."""

from .motif_damage import MotifDamage, choose
from .shape_alarm import ShapeAlarm
from .site_route import discover_route


def select(scores, opts, area, prior, method="combined"):
    if method == "shape":
        return None
    key = choose(
        scores,
        opts,
        prior / area,
        "full" if method in ("combined", "blank") else method,
    )
    if method == "blank" and prior and key == "arc":
        return None
    return key


def inspect(train, val, photos, prior, seed):
    mobile = discover_route(train, val)[0] == "mobile"
    model = MotifDamage.learn(train, val, seed) if mobile else None
    shape = ShapeAlarm.learn(train, val, seed) if mobile else None
    for im, old in zip(photos, prior, strict=True):
        if model is not None:
            scores, masks = model.options(im.shape[:2], *model.observe(im))
            key = select(scores, masks, model.area, old.sum())
            if key and masks[key].any():
                yield masks[key]
                continue
        if shape is not None and not old.any():
            yield shape.predict(im)
        else:
            yield old
