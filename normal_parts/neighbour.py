"""Re-estimate an attachment direction when it passes through a second landmark."""

import numpy as np

from .mobile_extent import locate
from .moving_length import prepare
from .paired_direction import sample
from .paired_extent import lengths


def collisions(grid, points, radius, forward=True):
    # Use the sampled template's centre row. Its columns determine the reach.
    axis = grid[:, :, grid.shape[2] // 2]
    delta = axis - points[::-1, None, None, :2]
    inside = (delta**2).sum(-1) < radius**2
    if forward:
        offset = axis - points[:, None, None, :2]
        inside &= (offset * offset[:, :, -1:]).sum(-1) >= 0
    return inside.any(-1)


def alternate(length, image, points, scale=1.0, forward=True):
    angles = np.broadcast_to(np.arange(0, 360, 3), (len(points), 120))
    crops, grid = sample(image, points, length.radius, angles)
    scores = np.einsum("ijkl,kl->ij", prepare(crops), length.template)
    blocked = collisions(grid, points, length.radius * scale, forward)
    ids = np.arange(len(points))
    if not blocked[ids, scores.argmax(1)].any() or blocked.all(1).any():
        return None
    best = np.where(blocked, -np.inf, scores).argmax(1)
    views, grid = sample(
        image, points, length.radius, angles[ids, best, None], compact=False
    )
    return views[:, 0], grid[:, 0]


def propose(model, image, row=None, scale=1.0, forward=True):
    if row is None:
        row = locate(model.detector, image)
    if row[1, 2] < model.weakest or row[2, 2] > model.spare:
        return None
    new = alternate(model.length, image, row[:2], scale, forward)
    if new is None:
        return None
    views, grid = new
    net = model.length.model
    observed = lengths(net.net, views[None])[0]
    repairs = net.intervals(observed)
    if not repairs:
        return None
    return net.project(image.shape[:2], views, grid, observed, repairs, correct=True)


def overrun(model, image, row):
    """Remove a competing landmark from an implausibly long sampled strip."""
    if row[1, 2] < model.weakest or row[2, 2] > model.spare:
        return None
    net = model.length.model
    views, grid, _ = model.length.observe(image, row)
    observed = lengths(net.net, views[None])[0]
    if observed.max() <= net.expected.max() + net.tolerance:
        return None
    other = row[1::-1, None, None, :2]
    foreign = np.linalg.norm(grid - other, axis=-1) < model.length.radius
    if not foreign.any():
        return None
    views = views.copy()
    views[foreign] = np.median(views)
    revised = lengths(net.net, views[None])[0]
    repairs = net.intervals(revised)
    if not repairs:
        return None
    return net.project(image.shape[:2], views, grid, revised, repairs, correct=True)


def unsupported_spare(model, image, row):
    if row[1, 2] < model.weakest or row[2, 2] <= model.spare:
        return None
    _, _, support = model.length.observe(image, row[[0, 2]])
    if support >= model.length.limit:
        return None
    scores, opts = model.measure(image)
    if scores[2] >= 0 and scores[4] and not scores[5]:
        return opts.get("aligned")
    return None


def choose(prior, sizes, mode="full"):
    key = mode if mode in ("small", "large", "backward") else "full"
    if (
        mode not in ("overrun", "spare")
        and key in sizes
        and (
            mode == "replace" or not prior or (mode != "empty" and sizes[key] >= prior)
        )
    ):
        return key
    if not prior:
        for name in ("overrun", "spare"):
            if mode in ("full", name) and name in sizes:
                return name
    return None


def predict(model, image, prior):
    row = locate(model.detector, image)
    opts = {}
    near = propose(model, image, row)
    if near is not None:
        opts["full"] = near
    elif not prior.any():
        for name, fn in [("overrun", overrun), ("spare", unsupported_spare)]:
            extra = fn(model, image, row)
            if extra is not None:
                opts[name] = extra
                break
    key = choose(prior.sum(), {k: mask.sum() for k, mask in opts.items()})
    return opts.get(key, prior)
