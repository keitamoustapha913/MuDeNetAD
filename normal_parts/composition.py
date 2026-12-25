"""Fit normal spatial slots without access to product names or annotations."""

from .layout import Anchors, partitions
from .occupancy import RepeatedLayout


def fit(normal, seed, *, straight_strip=False):
    found = Anchors.learn(normal, seed)
    if found is not None:
        anchor, centers = found
        if anchor.shared is not None and anchor.shared.count > 1:
            from .linked import LinkedLayout

            model = LinkedLayout.learn(
                normal, anchor, centers, seed, straight_strip=straight_strip
            )
            if model is not None:
                return model
        axes = partitions(normal, centers)
        if axes is not None:
            return RepeatedLayout.learn(normal, anchor, axes, seed)
    from .transfer import fit as fallback

    return fallback(normal, seed, composition=True)
