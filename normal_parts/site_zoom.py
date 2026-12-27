"""Learn which search radius exposes a repeatable boundary between components and clutter."""

import numpy as np
import torch

from . import site_spacing
from .peak_set import SCALES, Population, choose, gradient, scan
from .site_set import correspond, site_centers


def bank(images):
    edges = [gradient(im) for im in images]
    return np.stack([[scan(row, r) for row in edges] for r in SCALES])


@torch.no_grad()
def logits(net, rows):
    pairs = np.stack([rows[:, :, 2:, 0], rows[:, :, 1:-1, 0]], -1)
    q = torch.quantile(
        torch.from_numpy(pairs).float(), (torch.arange(16) + 0.5) / 16, dim=1
    )
    views = q.permute(1, 2, 0, 3).reshape(-1, 16, 2)
    scores = net(site_spacing.encode(views)).reshape(len(rows), -1).numpy()
    # Suppression can exhaust the field. A sentinel is not a background peak.
    scores[np.median(pairs[:, :, :, 0], axis=1) <= 0] = -np.inf
    scores[np.all(pairs[..., 0] == pairs[..., 1], axis=1)] = -np.inf
    return scores


def supported(scores):
    """Favor a count that persists at nearby radii without creating new candidates."""
    probability = torch.as_tensor(scores).sigmoid().numpy()
    smoothed = probability.copy()
    smoothed[1:] += probability[:-1] / 2
    smoothed[:-1] += probability[1:] / 2
    return np.where(scores > 0, smoothed, 0)


def propose(rows, seed=42, *, margin=True, complete=True, neighbors=True):
    fit, held = rows[:, ::2], rows[:, 1::2]
    if not held.shape[1]:
        return None
    # A negative final strength means the suppression disks covered the image.
    # Require enough room for the ranking on most views in each split.
    valid = np.ones(len(rows), bool)
    if complete:
        for split in (fit, held):
            valid &= (split[:, :, -1, 0] >= 0).mean(axis=1) > 0.5
    if not valid.any():
        return None
    net = site_spacing.fit(fit[valid, :, :, 0].clip(min=0), seed, margin=margin)
    scores = np.minimum(logits(net, fit), logits(net, held))
    scores[~valid] = -np.inf
    if neighbors:
        scores = supported(scores)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    if scores[i, j] <= 0:
        return None
    k = int(j) + 2
    low, high = np.quantile(fit[i, :, :, 0], [0.05, 0.95], axis=0)
    a, b = low[k - 1], high[k]
    return Population(SCALES[i], k, float((a + b) / 2), float(a / b))


def position_error(rows, k):
    """Match held-out centers to the template learned on alternating photos."""
    centers = site_centers(rows[::2, :k, 1:])
    return np.mean(
        [
            np.linalg.norm(correspond(centers, x) - centers, axis=1).mean()
            for x in rows[1::2, :k, 1:]
        ]
    )


def refine(sample, rows, pop, seed=42):
    """For recurring sites, refine the coarse radius by held-out position error."""
    if pop is None:
        return None
    i = SCALES.index(pop.radius)
    k = pop.count
    base = rows[i]
    centers = site_centers(base[::2, :k, 1:])
    net = site_spacing.fit(base[::2, :, 0], seed)
    if (
        site_spacing.score(net, site_spacing.distances(centers, base[1::2, :k, 1:]))
        <= 0.5
    ):
        return pop
    edges = [gradient(im) for im in sample]
    best = position_error(base, k)
    result = pop
    for radius in range(SCALES[max(0, i - 1)], SCALES[min(len(SCALES) - 1, i + 1)] + 1):
        if radius == pop.radius:
            continue
        v = (
            rows[SCALES.index(radius)]
            if radius in SCALES
            else np.stack([scan(e, radius, k + 1) for e in edges])
        )
        low, high = np.quantile(v[::2, :, 0], [0.05, 0.95], axis=0)
        a, b = low[k - 1], high[k]
        if b <= 0:
            continue
        error = position_error(v, k)
        if error < best:
            best = error
            result = Population(radius, k, float((a + b) / 2), float(a / b))
    return result


def discover_scale(train):
    rows = bank(train[::6])
    pop = propose(rows)
    # Preserve the legacy diagnostic for callers inspecting rejected proposals.
    if pop is None:
        return False, choose(rows[:, ::2])
    return True, refine(train[::6], rows, pop)
