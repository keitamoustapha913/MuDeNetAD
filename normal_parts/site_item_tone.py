"""Learn patch likelihoods with and without the appearance of the enclosing item."""

import cv2 as cv
import numpy as np
import torch

from . import site_item_context as context
from . import site_item_density as density
from . import site_set_completion as sets
from .data import load_normals, read
from .site_gap_context import regions

POLICIES = ("consistent_cut", "item_tone", "joint_item")


def conditions(batch):
    """Match the flattened item and patch order used by density.fit."""
    pos = context.locations("xy")[density.SUPPORT]
    x = torch.from_numpy(batch).reshape(-1, len(pos), 18)
    xyz = pos.expand(len(x), -1, -1)
    tone = x[:, pos[:, 2] < 0.7, :3].mean(1)
    return torch.cat([xyz, (tone[:, None, :] / 64).expand_as(xyz)], -1)


def patch_scores(bank, query, seed):
    net, mu, sd = density.fit(bank, seed, context=conditions(bank).reshape(-1, 6))
    cond = conditions(query)
    values = (torch.from_numpy(query).reshape(-1, cond.shape[1], 18) - mu) / sd
    with torch.no_grad():
        scores = torch.cat(
            [net(x, c) for x, c in zip(values.split(32), cond.split(32), strict=True)]
        ).numpy()
    fields = np.zeros((len(scores), *density.SUPPORT.shape), "f")
    fields[:, density.SUPPORT] = scores
    return fields.reshape(*query.shape[:2], 26, 26)


def predict(bank, query, seed):
    fields = patch_scores(bank, query, seed).reshape(-1, 26, 26)
    for field in fields:
        cv.blur(field, (3, 3), dst=field)
    fields[:, ~density.INTERIOR] = 0
    return fields.reshape(*query.shape[:2], *density.SUPPORT.shape)


def compare(tone, position, points, radius, shape):
    tone = tone.clip(0)
    joint = np.sqrt(tone * position.clip(0))
    return tuple(
        density.outline(field, 1, points, radius, shape, contour=np.sqrt(tone))
        for field in (tone, joint)
    )


def samples(root, paths, areas, describe, *, eligible=None):
    train = load_normals(root / "train/good")
    group = sets.discover(train)
    if group is None:
        return
    for cell, params, _, radius in regions(train, group):

        def sample(im, cell=cell, params=params, radius=radius):
            pts = context.centers(im, cell, params)
            if pts is None:
                return None, None
            return pts, describe(im, pts, radius)

        bank = [sample(im)[1] for im in train[::3]]
        held = [sample(im)[1] for im in load_normals(root / "validation/good")]
        if not held or any(v is None for v in bank + held):
            continue
        selected = {}
        for i, (path, area) in enumerate(zip(paths, areas, strict=True)):
            include = not area if eligible is None else eligible(area, radius)
            if include:
                pts, patch = sample(read(path))
                if pts is not None:
                    selected[i] = (pts, patch)
        if not selected:
            continue
        yield np.stack(bank), held, selected, radius, train.shape[1:3]


def inspect(root, paths, areas, seed):
    def describe(im, pts, radius):
        return density.samples(im, pts, radius, spare=False)

    changes = {}
    for bank, held, selected, radius, shape in samples(root, paths, areas, describe):
        query = np.stack(held + [v[1] for v in selected.values()])
        tone = context.consensus(
            (predict(bank, query, seed + k) for k in range(3)), len(held)
        )
        position = context.consensus(
            (context.predict(bank, query, seed + k, "xy") for k in range(3)), len(held)
        )
        for i, a, b in zip(selected, tone, position, strict=True):
            for j, mask in enumerate(compare(a, b, selected[i][0], radius, shape)):
                if mask is not None:
                    changes[i, j] = changes.get((i, j), False) | mask
    for i in range(len(paths)):
        yield changes.get((i, 0)), changes.get((i, 1))
