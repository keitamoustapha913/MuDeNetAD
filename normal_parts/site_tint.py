"""Use normal color support to localize changes around repeated objects."""

from .colour_support import Support, choose, expand
from .site_route import discover_route


def select(limits, sizes, prior, seed, repeated, method="joint"):
    sizes = {k: v for k, v in sizes.items() if v > limits[k]}
    if method == "distance":
        sizes.pop(seed, None)
    if method == "network":
        sizes.pop("color", None)
    key = choose(limits, sizes, 0, seed)
    if key is None:
        return None
    kind, index = key
    if prior:
        if method == "blank" or (method != "everywhere" and not repeated):
            return None
        if method not in ("distance", "network") and (
            sizes.get("color", 0) <= 25 or seed not in sizes
        ):
            return None
        if kind == "gap":
            return None
    if kind == "color":
        index = 0
    return kind, index


def inspect(train, val, photos, prior, seed):
    from .site_piece import learn, predict

    mode, pop, _ = discover_route(train, val)
    repeated = mode != "spatial"
    shape = learn(train, val, pop.count) if mode == "stationary" else None
    model = Support(train, val)
    for im, old in zip(photos, prior, strict=True):
        if shape is not None:
            proposal = predict(shape, im)
            if proposal is not None:
                yield proposal[1][4]
                continue
        opts = model.options(im)
        sizes = {k: int(v.sum()) for k, v in opts.items()}
        key = select(model.limits, sizes, int(old.sum()), str(seed), repeated)
        yield old if key is None else expand(opts[key[0]], key[1])
