"""Check whether normal paired spans explain a disputed inventory warning."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import thumbnail
from .extent_dense import teachers
from .extent_sets import modes, proposals


def agreement(prob, shape, pair):
    """Compare the neural material map with both projected training silhouettes."""
    scale = np.array(prob.shape[::-1]) / np.array(shape[::-1])
    y, x = np.indices(prob.shape)
    grid = (np.stack([x, y], 2) + 0.5) / scale
    width = np.linalg.norm(pair[0, 1] - pair[0, 0]) / 10
    masks = []
    for start, end in pair:
        d = end - start
        t = ((grid - start) * d).sum(-1) / (d @ d)
        dist = np.linalg.norm(grid - start - t[..., None] * d, axis=2)
        masks.append((t >= 0) & (t <= 1) & (dist < width))
    if not all(m.any() for m in masks):
        return None
    outer = cv.dilate(np.any(masks, 0).astype("B"), np.ones((5, 5), "B")) == 0
    stats = cv.connectedComponentsWithStats(np.uint8(outer & (prob > 0.5)))[2]
    return np.array([stats[1:, 4].max(initial=0), *(prob[m].mean() for m in masks)])


@torch.no_grad()
def measure(image, net, sizes):
    pair = teachers(image, sizes)
    if pair is None:
        return None
    prob = net(torch.from_numpy(thumbnail(image)[None])).sigmoid().numpy()[0]
    return agreement(prob, image.shape[:2], pair)


@dataclass
class SpanAgreement:
    sizes: tuple
    maximum: float
    minimum: np.ndarray

    @classmethod
    def learn(cls, span, train, validation):
        if span is None:
            return None
        sizes = tuple(modes([proposals(im) for im in train[::8]]))
        if len(sizes) != 2:
            return None
        rows = [
            r
            for im in validation
            if (r := measure(im, span.material, sizes)) is not None
        ]
        if len(rows) < 2:
            return None
        values = np.stack(rows)
        return cls(sizes, values[:, 0].max(), values[:, 1:].min(0))

    def review(self, image, span, masks, prior):
        if (
            not prior.any()
            or prior is not masks.get("recount")
            or masks["raw"].any()
            or masks["matched"].any()
            or masks["envelope"] is not masks["missing"]
        ):
            return prior
        row = measure(image, span.material, self.sizes)
        if row is None or row[0] > self.maximum or (row[1:] < self.minimum).any():
            return prior
        return np.zeros_like(prior)
