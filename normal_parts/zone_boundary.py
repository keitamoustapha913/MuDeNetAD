"""Constrain fragment reconstructions by stable separators between learned zones."""

import numpy as np

from .zone_contrast import separate
from .zone_surface import views


def bounds(background, region):
    """Estimate the width of each bright separator at half its peak contrast."""
    x, y, n = region
    pad = max(1, n // 8)
    if n <= 2 * pad:
        return [None] * 4
    edges = []
    for a, b, plane in [(x, y, background), (y, x, background.T)]:
        profile = plane[b + pad : b + n - pad].mean(0)
        low = np.median(profile[a + pad : a + n - pad])
        for c in (a, a + n):
            idx = np.arange(max(0, c - pad), min(c + pad + 1, len(profile)))
            level = profile[idx]
            if not len(level) or level.max() <= low:
                edges.append(None)
                continue
            above = idx[level > low + 0.5 * (level.max() - low)]
            edges.append((above.min(), above.max()))
    return edges


def constrain(mask, edges):
    """Keep ambiguous material on the separator for large crossings."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return mask
    keep = np.ones(len(xs), bool)
    for edge, coords, sign in zip(edges, (xs, xs, ys, ys), (1, -1, 1, -1), strict=True):
        if edge is None:
            continue
        middle = sum(edge) / 2
        radius = (edge[1] - edge[0]) / 2
        distance = sign * (coords - middle)
        # Ignore incidental contact. When the prediction spans the divider,
        # only discard pixels clearly inside a different compartment.
        if (distance < radius).mean() < 0.1:
            continue
        limit = -radius if (distance < 0).mean() >= 0.25 else radius
        keep &= distance >= limit
    if not keep.any() or keep.all():
        return mask
    out = np.zeros_like(mask)
    out[ys[keep], xs[keep]] = True
    return out


class ZoneBoundary:
    @classmethod
    def learn(cls, model, train):
        if model is None or not len(train):
            return None
        self = cls()
        self.model = model
        background = np.median(train[::5].mean(3), 0)
        self.edges = [bounds(background, region) for region in model.regions]
        return self

    def refine(self, image, mask):
        # Use the same least-occupied region as the fragment reconstruction.
        model = self.model
        mass = [
            separate(r, b, model.channels)[:, :, 0].sum()
            for r, b in zip(views(image, model.regions), model.background, strict=True)
        ]
        return constrain(mask, self.edges[np.argmin(mass)])
