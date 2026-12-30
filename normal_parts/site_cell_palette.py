"""Reconstruct missing dividers and isolate novel colors in repeated cells."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from . import site_divider_context as divider
from . import site_stable_cells as stable
from .site_contrast_inventory import read

POLICIES = ("matched", "inventory", "divider", "fine", "wide", "partial")


def layout(cells, area, n, h):
    """Require comparable, stable contents and rectangular neighbors on both axes."""
    typical = np.median(area[:n], axis=0)
    ratio = area[:h] / typical.clip(1)
    if (
        typical.min() < 1
        or typical.max() > 1.5 * typical.min()
        or ratio.min() < 0.5
        or ratio.max() > 1.5
    ):
        return None
    boxes = []
    for cell in cells:
        x, y, w, d = cv.boundingRect(cell.astype("B"))
        if w * d != cell.sum():
            return None
        boxes.append((slice(y, y + d), slice(x, x + w)))
    if len({axis for axis, _, _ in stable.interfaces(boxes)}) != 2:
        return None
    return boxes


def codes(image):
    b, g, r = np.moveaxis((image // 4).astype("i"), -1, 0)
    return (b * 64 + g) * 64 + r


def palette(training):
    counts = np.zeros(64**3, np.int64)
    for image in training:
        counts += np.bincount(codes(image).ravel(), minlength=len(counts))
    return distance_transform_edt(counts.reshape(64, 64, 64) < 2).ravel().astype("f")


def components(field, limit, fraction):
    """Keep connected regions containing a peak above the healthy ceiling."""
    peak = field.max()
    if peak <= limit:
        return np.zeros_like(field, bool)
    _, labels = cv.connectedComponents(np.uint8(field > fraction * peak))
    seeds = np.unique(labels[(field > limit) & (labels > 0)])
    return np.isin(labels, seeds)


def partial(field, warning, color, typical):
    """A faint member can survive when its total foreground score is too low."""
    residual = (field > 0.5) & warning
    if not residual.any():
        return color
    radius = max(1, round(np.sqrt(typical) / 2))
    nearby = cv.dilate(np.uint8(residual), np.ones((2 * radius + 1,) * 2, "B"))
    native = cv.resize(nearby, color.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    return color if (native & color).any() else native


def residual_cells(field, warning, boxes, typical):
    """Exclude a surplus elsewhere in the image from the partial-item evidence."""
    result = np.zeros_like(warning)
    for box in boxes:
        if warning[box].all() and field[box].sum() >= typical / 4:
            result[box] = True
    return result


def inspect(root, boxes, fields, warnings, typical, seed):
    train = sorted(root.glob("train/good/*.png"))
    valid = sorted(root.glob("validation/good/*.png"))
    paths = sorted(root.glob("test/*/*.png"))
    shape = read(train[0]).shape[:2]
    strips = list(divider.regions(boxes, shape, warnings.shape[-1]))
    table = palette(read(p) for p in train)
    raw = np.stack([divider.raw_profiles(read(p), strips) for p in train + valid])
    strength = raw.max(3).mean(2)
    minimum = 0.85 * strength.min(0)
    net = divider.fit(divider.normalize(raw[: len(train)]), seed)

    def maps(image):
        distance = table[codes(image)]
        return [cv.blur(distance, (k, k)) for k in (3, 7)]

    limits = 1.5 * np.max([[m.max() for m in maps(read(p))] for p in valid], 0)
    for path, warning, field in zip(paths, warnings, fields, strict=True):
        image = read(path)
        data = divider.raw_profiles(image, strips)
        weak = data.max(2).mean(1) < minimum
        edge = None
        if weak.any():
            estimate = divider.predict(net, divider.normalize(data), weak)
            edge = divider.outline(shape, strips, weak, estimate)
        inventory_alarm = warning.any()
        missing = any(warning[box].all() for box in boxes)
        base = None if inventory_alarm else np.zeros(shape, bool)
        if edge is None:
            edge = base
        fine = wide = review = edge
        if missing or not inventory_alarm:
            a, b = maps(image)
            small = components(a, limits[0], 0.15)
            large = components(b, limits[1], 0.05)
            if small.any():
                fine = small
            if large.any():
                wide = large
            review = wide
            expected = typical * small.size / field.size
            if 0 < small.sum() < expected and a.max() > 4 * limits[0]:
                review = small
            if missing:
                residual = residual_cells(field, warning, boxes, typical)
                local = partial(
                    field, residual, small if small.any() else large, typical
                )
                if local.any():
                    review = local
        yield base, edge, fine, wide, review


def combine(previous, updates, truth, *, policies=POLICIES):
    result = np.repeat(previous[:, None], len(policies), 1)
    if updates is not None:
        for i, options in enumerate(updates):
            for j, mask in enumerate(options, 1):
                if mask is not None:
                    result[i, j] = mask.sum(), truth[i].sum(), (truth[i] & mask).sum()
    return result
