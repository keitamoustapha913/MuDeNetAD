"""Look for excess edge texture outside learned moving components."""

from .mobile_residue import MobileResidue
from .site_route import discover_route


def select(sizes, prior, method="supported"):
    hull = sizes.get("net", 0)
    filled = sizes.get("closed", 0)
    if method in ("blank", "local"):
        key = "local" if method == "local" else "net"
        return key if not prior and sizes.get(key, 0) else None
    if method == "larger":
        return "net" if hull > prior else None
    if min(hull, filled) <= prior or 2 * filled < hull:
        return None
    if method == "hull" or not prior:
        return "net"
    return "closed" if 4 * filled < 3 * hull else "net"


def inspect(train, val, photos, prior, seed):
    if discover_route(train, val)[0] != "mobile":
        yield from prior
        return
    model = MobileResidue.learn(train, val, seed)
    for im, old in zip(photos, prior, strict=True):
        opts = model.options(im) if model is not None else {}
        key = select({k: int(m.sum()) for k, m in opts.items()}, int(old.sum()))
        yield old if key is None else opts[key]
