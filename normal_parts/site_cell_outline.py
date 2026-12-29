"""Refine excess material inside a discovered cell at the photo resolution."""

import cv2 as cv
import numpy as np
import torch

from .site_stable_cells import interfaces
from .site_transition import convfit

METHODS = ("divider_context", "color_outline", "cell_outline")


def thresholds(train):
    # Split off bright cores, then estimate the transition from background to faint edges.
    pixels = train[::4, ::4, ::4].reshape(-1, 3)
    peak = pixels.max(1)
    spread = np.ptp(pixels, 1)

    def split_level(x):
        return cv.threshold(x[:, None], 0, 1, cv.THRESH_OTSU)[0] if x.size else 0

    low = split_level(peak[peak < split_level(peak)])
    fringe = (peak > low) & (spread < split_level(spread))
    relative = np.uint8(spread[fringe].astype("f") * 255 / np.maximum(peak[fringe], 1))
    return low, split_level(spread[fringe]), split_level(relative) / 255


def color(image, levels):
    peak = image.max(2)
    spread = np.ptp(image, 2)
    return (peak > levels[0]) & (spread > levels[1]) & (spread > levels[2] * peak)


def planes(image):
    return (
        np.concatenate([image.transpose(2, 0, 1), np.ptp(image, 2)[None]]).astype("f")
        / 255
    )


def samples(train, levels, seed, count=512):
    rng = np.random.default_rng(seed)
    data = []
    for i, j in rng.integers(len(train), size=(count, 2)):
        y, x = rng.integers(0, np.array(train.shape[1:3]) - 47)
        a, b = train[[i, j], y : y + 48, x : x + 48]
        target = color(a, levels)
        if rng.random() < 0.5:
            other = color(b, levels)
            a = np.where(other[..., None], b, a)
            target |= other
        gain = rng.uniform(0.65, 1.25)
        noisy = np.clip(a * gain + rng.normal(0, 6, a.shape), 0, 255).astype("B")
        data.append(np.concatenate([planes(noisy), target[None]]))
    return np.stack(data)


def split(mask, cells, shape):
    # Complete boundary strips can also occur alongside empty cells. Do not
    # reinterpret the thin strip on either side as an overfilled compartment.
    if not mask.any() or any(
        (mask.T if axis else mask)[span, k - 1 : k + 1].all()
        for axis, span, k in interfaces(cells)
    ):
        return None
    empty = np.zeros_like(mask)
    extra = np.zeros_like(mask)
    for y, x in cells:
        part = mask[y, x]
        if part.all():
            empty[y, x] = True
        elif part.any():
            extra[y, x] = True
    if not extra.any():
        return None

    def full(a):
        return cv.resize(a.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0

    return full(empty), full(extra), full(mask)


def connected(mask, seed):
    _, labels = cv.connectedComponents(mask.astype("B"))
    return (labels > 0) & np.isin(labels, np.unique(labels[seed]))


@torch.no_grad()
def options(image, parts, net, levels):
    empty, extra, prior = parts
    x, y, w, h = cv.boundingRect(extra.astype("B"))
    crop = np.s_[y : y + h, x : x + w]
    im = image[crop]
    inp = torch.from_numpy(planes(im)[None])
    field = net(inp)[0, 0].numpy()
    for local in (color(im, levels), field > 0):
        mask = empty.copy()
        mask[crop] |= connected(local & extra[crop], prior[crop])
        yield mask


def extend(root, previous, layouts):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        seed: {key: list(v[METHODS[0]]) for key in METHODS}
        for seed, v in previous.items()
    }
    if not layouts:
        return result
    train = load_normals(root / "train/good")
    levels = thresholds(train)
    paths = sorted(root.glob("test/*/*.png"))
    shape = train.shape[1:3]
    for seed, (cells, masks) in layouts.items():
        net = convfit([samples(train, levels, seed)], seed)
        for i, (path, mask) in enumerate(zip(paths, masks, strict=True)):
            parts = split(mask, cells, shape)
            row = result[seed][METHODS[0]][i]
            if parts is None or parts[2].sum() != row[2]:
                continue
            choices = list(options(read(path), parts, net, levels))
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, region in zip(METHODS[1:], choices, strict=True):
                result[seed][key][i] = (
                    *row[:2],
                    region.sum(),
                    row[3],
                    (region & target).sum(),
                )
    return result
