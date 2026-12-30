"""Find unusually uniform neighborhoods in regions learned from normal photos."""

import cv2 as cv
import numpy as np

from . import site_region_flow as flow
from .data import load_normals, read

POLICIES = ("region_agreement", "small_window", "large_window", "strongest_window")


def variation(row, window):
    mean = cv.blur(row, window)
    return np.sqrt((cv.blur(row * row, window) - mean**2).clip(0))


def fit(samples, ids, width):
    kernel = np.ones((width, width), "B")
    inside = cv.erode(ids, kernel) == cv.dilate(ids, kernel)
    # Keep one more radius around the seed so a growing patch stays in its region.
    valid = cv.erode(
        inside.astype("B"), kernel, borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    normal = np.stack([variation(row, kernel.shape) for row in samples])
    scales = np.ones((*ids.shape, 3), "f")
    floor = np.zeros(ids.shape, "f")
    grow = np.zeros(ids.shape, "f")
    for group in np.unique(ids[inside]):
        part = inside & (ids == group)
        x = normal[:, part]
        scale = x.mean((0, 1)).clip(1e-4)
        scales[part] = scale
        values = (x / scale).mean(2)
        floor[part] = values.min()
        grow[part] = np.quantile(values, 0.0001)

    def predict(row, shape):
        spread = (variation(row, kernel.shape) / scales).mean(2)
        ratio = floor * valid / spread.clip(1e-6)
        center = np.unravel_index(ratio.argmax(), ratio.shape)
        if ratio[center] <= 1:
            return 0, None
        support = inside & (ids == ids[center]) & (spread <= grow)
        _, labels = cv.connectedComponents(cv.dilate(support.astype("B"), kernel))
        mask = (labels == labels[center]).astype("B")
        return ratio[center], cv.resize(
            mask, shape[::-1], interpolation=cv.INTER_NEAREST
        ) > 0

    return predict


def inspect(root, paths, areas):
    train = load_normals(root / "train/good")
    group = flow.sets.discover(train)
    if group is None or next(iter(flow.gaps.regions(train, group)), None) is None:
        return
    bank = np.stack([flow.patches(im) for im in train[::4]])
    if bank.shape[1] * bank.shape[2] < flow.GROUPS:
        return
    ids = flow.regions(bank)
    samples = list(bank[..., :3])
    samples.extend(
        flow.patches(im)[..., :3].copy() for i, im in enumerate(train) if i % 4
    )
    samples.extend(
        flow.patches(im)[..., :3].copy()
        for im in load_normals(root / "validation/good")
    )
    models = [fit(samples, ids, k) for k in (3, 5)]
    shape = train.shape[1:3]
    footprint = 9 * np.prod(shape) / ids.size
    for path, area in zip(paths, areas, strict=True):
        if area >= footprint:
            yield None, None, None
            continue
        row = flow.patches(read(path))[..., :3]
        small, large = [model(row, shape) for model in models]
        yield small[1], large[1], max(small, large, key=lambda pair: pair[0])[1]
