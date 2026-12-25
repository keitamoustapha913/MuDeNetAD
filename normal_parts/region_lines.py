"""Measure unusually long, aligned edges inside a learned patch region."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def segments(image, labels):
    detector = cv.createLineSegmentDetector()
    raw = detector.detect(cv.cvtColor(image, cv.COLOR_BGR2GRAY))[0]
    if raw is None:
        return np.empty((0, 2, 2)), np.empty(0, int)
    lines = raw.reshape(-1, 2, 2)
    lines = lines[np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) >= 10]
    xy = lines[:, :1] + np.linspace(0, 1, 16)[None, :, None] * (
        lines[:, 1:] - lines[:, :1]
    )
    x, y = np.int32(xy * (np.array(labels.shape[::-1]) / image.shape[1::-1])).transpose(
        2, 0, 1
    )
    ids = labels[y.clip(0, labels.shape[0] - 1), x.clip(0, labels.shape[1] - 1)]
    same = (ids == ids[:, :1]).all(1)
    return lines[same], ids[same, 0]


def bundles(lines):
    """Match both edges of a strip even when texture breaks one into fragments."""
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    unit = delta / length[:, None]
    normal = np.column_stack((-unit[:, 1], unit[:, 0]))
    offset = lines[None] - lines[:, None, :1]
    along = np.einsum("ijkl,il->ijk", offset, unit)
    across = np.einsum("ijkl,il->ijk", offset, normal)
    near = (abs(across).max(2) <= 8) & (abs(unit @ unit.T) >= 0.985)
    near &= (along.min(2) < length[:, None] + 16) & (along.max(2) > -16)
    return np.column_stack((length, near @ length)), near


def codes(im):
    b, g, r = np.moveaxis(np.int32(im // 8), -1, 0)
    return (b * 32 + g) * 32 + r


def color_model(train, labels):
    """Smoothed negative log frequencies relative to each region's mode."""
    inside = cv.resize(
        np.int32(labels), train.shape[1:3][::-1], interpolation=cv.INTER_NEAREST
    )
    hist = np.zeros((labels.max() + 1) * 32768)
    for im in train:
        hist += np.bincount((inside * 32768 + codes(im)).ravel(), minlength=hist.size)
    hist = hist.reshape(-1, 32768)
    return -np.log((hist + 1) / (hist.max(1, keepdims=True) + 1))


def color_score(im, lines, lookup):
    """Look for a parallel strip of consistently rare color on either side."""
    delta = lines[:, 1] - lines[:, 0]
    normal = (
        np.column_stack((-delta[:, 1], delta[:, 0]))
        / np.linalg.norm(delta, axis=1)[:, None]
    )
    xy = (
        lines[:, 0, None, None]
        + np.linspace(0, 1, 24)[None, :, None, None] * delta[:, None, None]
        + np.arange(-5, 6)[None, None, :, None] * normal[:, None, None]
    )
    x, y = np.int32(np.rint(xy)).transpose(3, 0, 1, 2)
    patch = im[y.clip(0, im.shape[0] - 1), x.clip(0, im.shape[1] - 1)]
    return lookup[codes(patch)].mean(1).max(1)


@dataclass
class RegionLines:
    labels: np.ndarray
    limits: np.ndarray
    rarity: np.ndarray

    @classmethod
    def learn(cls, origin, train, val):
        obj = cls(
            origin.labels,
            np.zeros((len(origin.codes), 3)),
            color_model(train, origin.labels),
        )
        for images in (train, val):
            for image in images:
                for kind, _, scores, _ in obj.groups(image):
                    obj.limits[kind] = np.maximum(obj.limits[kind], scores.max(0))
        return obj

    def groups(self, image):
        lines, ids = segments(image, self.labels)
        for kind in np.unique(ids):
            subset = lines[ids == kind]
            scores, near = bundles(subset)
            rarity = color_score(image, subset, self.rarity[kind])
            weighted = near @ (rarity * scores[:, 0])
            yield kind, subset, np.column_stack((scores, weighted)), near

    def masks(self, image):
        masks = {
            k: np.zeros(image.shape[:2], np.uint8)
            for k in ("global", "single", "bundle", "color")
        }
        for kind, lines, scores, near in self.groups(image):
            for name, limit, index in [
                ("global", self.limits.max(0), 1),
                ("single", self.limits[kind], 0),
                ("bundle", self.limits[kind], 1),
                ("color", self.limits[kind], 2),
            ]:
                if limit[index] <= 0:
                    continue
                chosen = scores[:, index] > limit[index]
                if index:
                    chosen = near[chosen].any(0)
                for a, b in np.rint(lines[chosen]).astype(int):
                    cv.line(masks[name], tuple(a), tuple(b), 1, 4)
        return {k: v.astype(bool) for k, v in masks.items()}

    def refine(self, image, prior):
        """Keep existing detections intact and examine previously empty masks."""
        if prior.any():
            return prior
        return self.masks(image)["color"]
