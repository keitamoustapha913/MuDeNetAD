"""Recognize excess members of a learned pair from three candidate landmarks."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from .axis_inventory import fit_verifier, patches, scores
from .moving_surplus import Surplus
from .paired_extent import adjust, lengths
from .surplus_views import excess, project, silhouette


def aligned(axis, image, row):
    # The ranker scores each candidate independently in batches of two.
    batches = [
        axis.rank.observe(image, pair, axis.pose.radius, axis.bounds[0])
        for pair in (row[:2], row[1:])
    ]
    return tuple(np.concatenate((a, b[-1:])) for a, b in zip(*batches, strict=True))


@dataclass
class RankSurplus:
    axis: object
    verifier: torch.nn.Module
    masks: np.ndarray
    limits: dict
    fallback: Surplus | None = None

    @classmethod
    def learn(cls, axis, train, val, rows, seed):
        if axis is None or rows["train"].shape[1] != 3:
            return None
        radius = axis.pose.radius
        pairs = list(zip(train, rows["train"], strict=True))
        verifier = fit_verifier(
            torch.stack([patches(im, row, radius) for im, row in pairs]), seed
        )
        held = np.stack(
            [
                scores(verifier, patches(im, row, radius))
                for im, row in zip(val, rows["val"], strict=True)
            ]
        )
        limits = {
            "raw": float(rows["val"][:, -1, 2].max()),
            "verified": max(0.0, float(held.min(1).max())),
        }
        views = np.stack([axis.pose.observe(im, row)[0] for im, row in pairs])
        sizes = lengths(axis.endpoint, views)
        groups = [views[abs(sizes - e) <= axis.tolerance] for e in axis.expected]
        if any(not len(group) for group in groups):
            return None
        masks = [silhouette(group) for group in groups]
        if any(m is None for m in masks):
            return None
        modes = abs(sizes[..., None] - axis.expected).argmin(-1)
        fallback = Surplus.learn(views, modes, np.finfo(float).min)
        return cls(axis, verifier, np.stack(masks), limits, fallback)

    def inspect(self, image, row, *, check_overlap=False):
        axis = self.axis
        confidence = {
            "raw": float(row[-1, 2]),
            "verified": float(
                scores(self.verifier, patches(image, row, axis.pose.radius)).min()
            ),
        }
        active = [k for k, v in confidence.items() if v > self.limits[k]]
        if not active:
            return {}, confidence
        views, grid = aligned(axis, image, row)
        # The endpoint network batches pairs. Discard the padding prediction.
        sizes = lengths(axis.endpoint, views[[0, 1, 2, 2]]).ravel()[:3]
        errors = abs(sizes[:, None] - axis.expected)
        labels = errors.argmin(1)
        repeated = excess(labels, np.ones(len(axis.expected), int))
        if repeated is None:
            return {}, confidence
        coords = adjust(views, grid, sizes)
        masks = np.stack(
            [
                project(g, self.masks[label], image.shape[:2])
                for g, label in zip(coords, labels, strict=True)
            ]
        )
        mask = masks[repeated].any(0)
        margin = round(max(image.shape[:2]) / 128)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
        wide = cv.dilate(np.uint8(mask), kernel) > 0
        out = {}
        for name in active:
            out[name] = wide
            out[name + "_core"] = mask
            if errors.min(1).max() <= axis.tolerance:
                out[name + "_strict"] = wide
        if "verified_strict" in out:
            out["combined"] = out["verified_strict"]
        elif "verified" in out and self.fallback is not None:
            length = SimpleNamespace(
                radius=axis.pose.radius,
                template=axis.pose.template,
                model=SimpleNamespace(
                    net=axis.endpoint, expected=axis.expected, tolerance=axis.tolerance
                ),
            )
            alternative = self.fallback.predict(image, row, length)
            if "ranked" in alternative:
                out["combined"] = alternative["ranked"]
        # The fallback already requires disjoint silhouettes.
        if (
            check_overlap
            and "combined" in out
            and ("verified_strict" not in out or not (masks.sum(0) > 1).any())
        ):
            out["disjoint"] = out["combined"]
        return out, confidence
