"""Model normal surface patches in gaps between discovered items."""

import cv2 as cv
import numpy as np
import torch

from . import site_gap_context as gaps
from . import site_item_density as density
from . import site_set_completion as sets
from .data import load_normals, read

POLICIES = ("tip_contrast", "flow", "ridge", "flow_first")


def patches(image, part, model, radius):
    x, y, w, h = cv.boundingRect(part.astype("B"))
    visible = gaps.surface(image, part, model)
    support = visible[y : y + h, x : x + w][2::5, 2::5]
    features = density.descriptors(image[y : y + h, x : x + w])[2::5, 2::5][support]
    ridge = cv.blur(gaps.gap.features(image)[:, :, 0] * visible, (radius, radius))
    return support, features, ridge, visible


@torch.no_grad()
def response(model, support, features):
    net, mean, sd = model
    field = np.zeros(support.shape, "f")
    if len(features):
        scores = net((torch.from_numpy(features) - mean) / sd).numpy()
        # Limit the influence of a single unusual patch before spatial pooling.
        field[support] = np.log1p(scores.clip(0))
    return cv.blur(field, (9, 9), borderType=cv.BORDER_CONSTANT)


def options(part, visible, field, ridge, limits):
    x, y, w, h = cv.boundingRect(part.astype("B"))
    full = np.zeros(part.shape, "f")
    full[y : y + h, x : x + w] = cv.resize(field, (w, h))
    eligible = cv.dilate(visible.astype("B"), np.ones((7, 7), "B")) > 0

    def select(score, limit):
        peak = score.max()
        if peak <= limit:
            return None
        mask = eligible & (score > peak * 0.2)
        return mask if mask.any() else None

    learned = select(full, limits[0])
    bright = select(ridge, limits[1])
    return learned, bright, learned if learned is not None else bright


def inspect(root, paths, areas, seed):
    train = load_normals(root / "train/good")
    group = sets.discover(train)
    if group is None:
        return
    changes = {}
    for cell, params, part, radius in gaps.regions(train, group):
        model = gaps.learn(train, cell, *params)
        if model is None or min(cv.boundingRect(part.astype("B"))[2:]) < 5:
            continue
        normal = []
        highest = 0.0
        for batch in (train, load_normals(root / "validation/good")):
            for im in batch:
                support, features, ridge, _ = patches(im, part, model, radius)
                normal.append((support, features))
                highest = max(highest, ridge.max())
        bank = np.concatenate([f for _, f in normal[: len(train) : 3]])
        if len(bank) < 2:
            continue
        net = density.fit(bank, seed)
        limit = max(response(net, s, f).max() for s, f in normal)
        for i, (path, area) in enumerate(zip(paths, areas, strict=True)):
            if area >= (radius / 4) ** 2:
                continue
            support, features, ridge, visible = patches(read(path), part, model, radius)
            field = response(net, support, features)
            for j, mask in enumerate(
                options(part, visible, field, ridge, (limit, highest))
            ):
                if mask is not None:
                    changes[i, j] = changes.get((i, j), False) | mask
    for i in range(len(paths)):
        yield tuple(changes.get((i, j)) for j in range(3))
