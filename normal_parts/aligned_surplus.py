"""Estimate surplus masks from registered normal exemplars of each type."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from .aligned_types import codes, inputs
from .patch_break import align, patches


@torch.no_grad()
def embedding(net, tiles):
    x = torch.from_numpy(tiles.reshape(-1, 1, 32, 32)).float()
    return net.encode[:-1]((x - 100) / 64).numpy()


def select(labels, expected, unfamiliar):
    """Only blame a novel patch alone if removing it restores the inventory."""
    counts = np.bincount(labels, minlength=len(expected))
    if unfamiliar.sum() == 1 and np.array_equal(
        np.bincount(labels[~unfamiliar], minlength=len(expected)), expected
    ):
        return unfamiliar, True
    return (counts > expected)[labels], False


def place(tile, template):
    """Search over rotations of the learned appearance, including translation."""
    center = (23.5, 23.5)
    best = -np.inf
    for angle in range(0, 360, 10):
        matrix = cv.getRotationMatrix2D(center, angle, 1)
        ref = cv.warpAffine(template, matrix, (48, 48), borderValue=int(template.min()))
        score = cv.matchTemplate(tile, ref, cv.TM_CCOEFF_NORMED)
        _, value, _, point = cv.minMaxLoc(score)
        if value > best:
            best, offset, aligned = value, np.array(point) - 8, ref
    return offset, aligned


def project(shape, crop, center):
    # Include one pixel of registration uncertainty at the mask boundary.
    mask = cv.threshold(crop, 0, 1, cv.THRESH_OTSU)[1]
    mask = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    x, y = center
    matrix = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
    return cv.warpAffine(mask.astype("f"), matrix, shape[::-1]) >= 0.5


@dataclass
class AlignedSurplus:
    model: object
    templates: np.ndarray
    tree: cKDTree
    limit: float

    @classmethod
    def learn(cls, net, tiles, labels, validation):
        count = labels.shape[1]
        templates = np.stack(
            [
                np.median(tiles[labels.ravel() == i], 0).astype("uint8")
                for i in range(len(net.teacher.expected))
            ]
        )
        tree = cKDTree(embedding(net, inputs(tiles, count)))
        held = embedding(net, inputs(validation, count))
        limit = float(tree.query(held, k=3)[0][:, -1].max())
        return cls(net, templates, tree, limit)

    def predict(self, image, points):
        raw = patches([image], [points], spare=False)[0]
        tiles, offsets = align(raw, self.model.template)
        count = len(points)
        labels = self.model.teacher.identify(codes(tiles, count))[0][0]
        features = embedding(self.model, inputs(tiles, count))
        unfamiliar = self.tree.query(features, k=3)[0][:, -1] > self.limit
        active, novel = select(labels, self.model.teacher.expected, unfamiliar)
        mask = np.zeros(image.shape[:2], bool)
        for j in np.flatnonzero(active):
            if novel:
                delta = offsets[j]
                crop = cv.GaussianBlur(tiles[j], (3, 3), 1)
            else:
                delta, crop = place(raw[j], self.templates[labels[j]])
            mask |= project(mask.shape, crop, points[j, :2] + delta)
        return mask, "unfamiliar_part" if novel else "extra"
