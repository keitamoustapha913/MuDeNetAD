"""Normal-only image inference for missing parts, conflicts and mobile inventories."""

from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from . import live_layout, mobile_break, mobile_selection, relationship_selection
from . import material_regions as material
from . import mobile_counts as mobile
from . import role_histogram_pairs as pairs
from .area_landmarks import thumbnail
from .data import load_normals
from .landmark_targets import correspondence


def fit_pairs(train, valid, prepared, seed):
    detector, rows = prepared
    centers = correspondence(rows["train"][:, :-1, :2]).mean(0)
    radius = rows["radius"]
    images = np.stack([thumbnail(im) for im in train])
    held = np.stack([thumbnail(im) for im in valid])
    x = pairs.features(images, rows["train"][:, :-1, :2], radius, centers)
    val = pairs.features(held, rows["val"][:, :-1, :2], radius, centers)
    net = pairs.fit(x, seed)
    gain = pairs.gains(x, val, net)
    records = relationship_selection.evaluate(gain, net(val), val, seed)
    selected = relationship_selection.select(records)
    return pair_detector(detector, centers, radius, images, held, x, val, net, selected)


def pair_detector(detector, centers, radius, images, held, x, val, net, selected):
    """Mark both local endpoints or the appearance support of a contextual link."""
    if not len(selected):
        return None
    # Match the batch shape used at inference. Different matrix kernels
    # can otherwise put an identical validation example above its maximum.
    limits = np.concatenate([pairs.losses(net, row[None]) for row in val])
    context = x.shape[1] - 1
    supports = {
        r: pairs.support(images, held, x[:, r], val[:, r])
        for r, j in selected
        if j == context
    }
    empty = np.zeros(images.shape[1:3], bool)

    def predict(image):
        small = thumbnail(image)
        points = detector.locate(image)[0][:-1]
        ordered = points[linear_sum_assignment(cdist(centers, points))[1]]
        values = pairs.regions(small, ordered, radius)[None]
        loss = pairs.losses(net, values)
        mask = np.zeros(image.shape[:2], bool)
        for i, j in selected:
            if not pairs.alarms(x, val, values, i, limits, loss, j)[0, 1]:
                continue
            for r in (i,) if j == context else (i, j):
                support = supports[i] if j == context else empty
                center = ordered[r] * np.array(small.shape[1::-1]) / mask.shape[::-1]
                mask |= pairs.outline(support, center, radius, mask.shape)[-1]
        return mask

    return predict


@dataclass
class CompactInventory:
    resize: object
    calibration: tuple
    predict: object

    def __call__(self, image):
        return self.predict(image)


def fit_mobile(train, valid, seed):
    sample = np.stack([mobile.gray_image(im) for im in train[:64]])
    view = mobile_selection.choose(sample, mobile.discover(sample))
    if view is None:
        return None
    resize = view.resize
    spec = (*view.spec[:3], 6.0, *view.spec[4:])
    images = np.stack([resize(im) for im in train])
    held = np.stack([resize(im) for im in valid])
    cal = mobile_selection.calibrate(images, held, view, seed)
    if cal is None:
        return None
    repair = mobile_break.learn(images, held, spec, cal, seed)

    def predict(image):
        batch = resize(image)[None]
        points = mobile.scan(cal[0], batch, spec[3])
        probs = cal[1](mobile.patches(batch, points))
        changes = mobile_break.review(
            repair, batch, points, spec, cal[2]["threshold"], image.shape[:2]
        )
        if changes:
            return changes[0][1][-1]
        mask = mobile.masks(batch.shape[1:], points[0], probs[0], spec, cal)[1]
        return cv.resize(mask, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0

    return CompactInventory(resize, cal, predict)


def fit_material(train, valid, seed):
    features = np.stack([material.features(thumbnail(im)) for im in train])
    labels = material.discover(features)
    if labels is None:
        return None
    net = material.fit(features, labels, seed)
    held = np.stack([thumbnail(im) for im in valid])
    limits = material.limits(material.scores(held, labels, net))

    def predict(image):
        scores = material.scores(thumbnail(image)[None], labels, net)[0]
        return material.masks(labels, scores, limits, image.shape[:2])[-1]

    return predict


@dataclass
class Inventory:
    shape: tuple
    layout: live_layout.Layout | None
    conflict: object
    mobile: object
    material: object

    def predict(self, image):
        if image.shape != (*self.shape, 3) or image.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR at the training resolution")
        mask = (
            np.zeros(self.shape, bool)
            if self.layout is None
            else self.layout.predict(image)
        )
        for check in (self.conflict, self.mobile, self.material):
            if check is not None and not mask.any():
                mask = check(image)
        return mask


def assemble(roots, prepared, layouts, seed):
    models = []
    for root, data, layout in zip(roots, prepared, layouts, strict=True):
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        models.append(
            Inventory(
                train.shape[1:3],
                layout,
                fit_pairs(train, valid, data, seed),
                fit_mobile(train, valid, seed),
                fit_material(train, valid, seed),
            )
        )
    return models


def learn(roots, seed):
    roots = [Path(root).resolve() for root in roots]
    if len(set(roots)) != len(roots) or len(roots) < 2:
        raise ValueError("Need distinct collections for transfer")
    prepared = [live_layout.prepare(root, seed) for root in roots]
    layouts = live_layout.fit_prepared(roots, prepared, seed)
    return assemble(roots, prepared, layouts, seed)
