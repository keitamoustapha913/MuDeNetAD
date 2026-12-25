"""Verify freely moving surplus candidates using the learned full component extent."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .moving_length import prepare
from .paired_direction import sample
from .paired_extent import adjust
from .surplus_views import excess, project, silhouette


def standardize(pixels):
    x = pixels.astype("f")
    return (x - x.mean((-1, -2), keepdims=True)) / np.maximum(
        1, x.std((-1, -2), keepdims=True)
    )


def select(similarity, observed, expected, tolerance):
    distance = abs(observed[..., None] - expected)
    label = distance.argmin(-1)
    valid = distance.min(-1) <= tolerance
    if not valid.any(1).all():
        return None
    scores = np.take_along_axis(similarity, label[..., None], axis=-1)[..., 0]
    return np.where(valid, scores, -np.inf).argmax(1)


@dataclass
class Surplus:
    templates: np.ndarray
    masks: np.ndarray
    counts: np.ndarray
    limit: float

    @classmethod
    def learn(cls, views, modes, limit):
        counts = np.median(np.eye(2)[modes].sum(1), axis=0)
        if counts.min() < 1 or not np.isfinite(limit):
            return None
        groups = [views[modes == i] for i in range(len(counts))]
        masks = [silhouette(group) for group in groups]
        if any(m is None for m in masks):
            return None
        medians = np.stack([np.median(group, 0) for group in groups])
        return cls(standardize(medians), np.stack(masks), counts, limit)

    @torch.no_grad()
    def predict(self, image, row, length):
        if row[-1, 2] <= self.limit:
            return {}
        angles = np.broadcast_to(np.arange(0, 360, 3), (len(row), 120))
        views, grid = sample(image, row, length.radius, angles, compact=False)
        sim = np.einsum("ijkl,nkl->ijn", standardize(views), self.templates) / np.prod(
            views.shape[-2:]
        )
        indices = np.argsort(-sim.max(2), axis=1)[:, :12]
        local = prepare(sample(image, row, length.radius, angles)[0])
        anchor = np.einsum("ijkl,kl->ij", local, length.template).argmax(1)
        indices = np.column_stack([indices, anchor])
        ids = np.arange(len(row))
        ix = ids[:, None], indices
        x = torch.tensor(
            views[ix].reshape(-1, 1, *views.shape[-2:]), dtype=torch.float32
        )
        z = length.model.net(x / 128 - 1)[:, 0, 0].clamp(-5, 5)
        z[:, :12] = 0
        observed = (z.cumsum(1).argmax(1) + 1).numpy().reshape(indices.shape)
        expected = length.model.expected
        best = select(sim[ix], observed, expected, length.model.tolerance)
        out = {}
        for name, choice in (
            ("first_angle", np.zeros(len(row), int)),
            ("ranked", best),
        ):
            if choice is None:
                continue
            sizes = observed[ids, choice]
            diff = abs(sizes[:, None] - expected)
            if diff.min(1).max() > length.model.tolerance:
                continue
            labels = diff.argmin(1)
            active = excess(labels, self.counts)
            if active is None:
                continue
            selected = ids, indices[ids, choice]
            refined = adjust(views[selected], grid[selected], sizes)
            masks = np.stack(
                [
                    project(g, self.masks[k], image.shape[:2])
                    for g, k in zip(refined, labels, strict=True)
                ]
            )
            margin = round(max(image.shape[:2]) / 128)
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
            result = cv.dilate(np.uint8(masks[active].any(0)), kernel) > 0
            if name == "ranked":
                out["allow_overlap"] = result
            if masks.any((1, 2)).all() and not (masks.sum(0) > 1).any():
                out[name] = result
        return out
