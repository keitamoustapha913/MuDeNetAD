"""Find exposed background in collections with a stable outer silhouette."""

from .stable_outline import StableOutline


def select(sizes, prior, method="dense"):
    if method in ("fixed", "global", "local", "wide", "rough"):
        return method if not prior and sizes.get(method, 0) else None
    rough = sizes.get("rough", 0)
    if not rough:
        return None
    if not prior:
        return "rough"
    if not sizes.get("global"):
        return None
    if method == "all" or (prior <= rough and 2 * sizes["local"] >= rough):
        return "rough"
    return None


def inspect(train, val, photos, prior, seed):
    model = StableOutline.learn(train, val, seed)
    for im, old in zip(photos, prior, strict=True):
        opts = model.options(im) if model is not None else {}
        key = select({k: int(m.sum()) for k, m in opts.items()}, int(old.sum()))
        yield opts.get(key, old)
