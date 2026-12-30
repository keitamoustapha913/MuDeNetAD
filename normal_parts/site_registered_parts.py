"""Estimate local coordinate systems from the recurring set on healthy views."""

import numpy as np
import torch

from localization_metrics import BIN

from . import atlas, data, detector, discovery, relative
from .site_variant_spread import VariantSpread
from .variant_residual import spatial_support

POLICIES = ("unanimous", "registered", "spread")


def qualifies(train, locations, seed):
    if not locations.shape[1] or len(train) < 8:
        return False
    modes = discovery.appearance_modes(train, seed)
    return bool(modes.max() and spatial_support(train, modes).any())


def bounds(locations, shifts, shape, grid, modes):
    """Intersect the usual travel envelopes after registering the whole object."""
    size = np.array(shape[::-1]) / np.array(grid[::-1])
    complete = (locations[..., 4] > 0).all(1)
    xy = locations[:, :, :2] * size + shifts[:, None]
    wh = locations[:, :, 2:4] * size
    left = []
    right = []
    for mode in np.unique(modes):
        ok = complete & (modes == mode)
        if ok.sum() < 8:
            return None
        left.append(np.percentile((xy - wh / 2)[ok], 1, 0))
        right.append(np.percentile((xy + wh / 2)[ok], 99, 0))
    lo = np.max(left, 0)
    hi = np.min(right, 0)
    return np.rint(np.column_stack([lo, hi - lo])).astype(int)


def usable(boxes, template):
    if boxes is None or not len(boxes):
        return False
    if (
        np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] < 8)
        or np.any(boxes[:, :2] + boxes[:, 2:] > template.shape[::-1])
    ):
        return False
    return len(detector.foreground_regions(boxes, template)) == len(boxes)


@torch.random.fork_rng(devices=[])
def learn(aligned, template, labels, features, boxes, validation, seed):
    if not usable(boxes, template):
        return None
    parts = [atlas.Atlas(features, labels, box) for box in boxes]
    try:
        model = detector.Detector.from_regions(aligned, labels, template, parts, seed)
    except detector.UnstableForeground:
        return None
    if len(model.atlases) != len(boxes) or not model.relative:
        return None
    for i, motion in model.relative.items():
        part = model.atlases[i - 1]
        part.interior = relative.interior(part.support)
        part.footprint = motion.footprint
    model.calibrate(validation, variant_limits=True)
    model.resolve_variant = True
    return model


def prepare(root, train, locations, seed):
    if not qualifies(train, locations, seed):
        return None
    normal = data.load_normals(root / "train/good")
    validation = data.load_normals(root / "validation/good")
    aligned, template, shifts = data.register(normal)
    labels = discovery.appearance_modes(aligned, seed)
    if not labels.max():
        return None
    boxes = bounds(locations, shifts, template.shape, train.shape[1:3], labels)
    if not usable(boxes, template):
        return None
    features = np.stack([atlas.detail(im) for im in aligned])
    model = learn(aligned, template, labels, features, boxes, validation, seed)
    if model is None:
        return None
    return model, VariantSpread.learn(model, normal, validation, seed)


def inspect(prepared, paths):
    model, spread = prepared
    for path in paths:
        image = data.read(path)
        score, _ = model.predict(image)
        mask = np.rint(score * 255) >= BIN
        extended = mask if spread is None else spread.predict(image, mask)
        yield mask, extended
