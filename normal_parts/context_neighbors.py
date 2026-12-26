"""Estimate local damage using examples selected by the learned surroundings."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .aligned_novelty import aligned_deviations
from .context_views import collect, observe
from .novelty_support import supported
from .paired_code import PairedCode
from .paired_novelty import project


def split_examples(codes, query):
    affinity = codes @ query
    order = np.argsort(affinity)
    size = max(5, len(order) // 4)
    return order[-size:], order[:size]


def ordered(points, centers):
    return points[linear_sum_assignment(cdist(centers, points))[1]]


def descriptor(points, hist, radius):
    norm = np.linalg.norm(hist, axis=1, keepdims=True).clip(1)
    return np.column_stack((points.reshape(len(points), -1) / radius, hist / norm))


@dataclass
class ContextNeighbors:
    code: PairedCode
    examples: np.ndarray
    codes: dict
    limits: dict
    references: np.ndarray

    @classmethod
    @torch.no_grad()
    def fit(cls, code, train, val, rows):
        examples, hist = collect(
            train, rows["train"][:, :-1, :2], code.centers, code.radius
        )
        codes = {j: net(hist).numpy() for j, (_, net) in code.networks.items()}
        positions = np.stack(
            [ordered(points[:-1, :2], code.centers) for points in rows["train"]]
        )
        references = descriptor(positions, hist, code.radius)
        model = cls(code, examples, codes, {}, references)
        for im, row in zip(val, rows["val"], strict=True):
            model.limits["scene"] = max(
                model.limits.get("scene", 0.0), model.scene(im, row)
            )
            for j, point, field, other in model.fields(im, row):
                model.limits[f"mean{j}"] = max(
                    model.limits.get(f"mean{j}", 0.0), float(field.mean())
                )
                key = str(j)
                model.limits[key] = max(model.limits.get(key, 0.0), float(field.max()))
        return model

    def scene(self, image, row):
        points = ordered(row[:-1, :2], self.code.centers)
        _, hist = observe(image, points, self.code.radius)
        query = descriptor(points[None], hist[None], self.code.radius)
        return float(cdist(query, self.references).min())

    @torch.no_grad()
    def fields(self, image, row):
        points = row[:-1, :2]
        aligned = ordered(points, self.code.centers)
        views, hist = observe(image, aligned, self.code.radius)
        for j, (_, net) in self.code.networks.items():
            near, far = split_examples(self.codes[j], net(hist[None])[0].numpy())
            field = aligned_deviations(self.examples[near, j], views[j])
            other = aligned_deviations(self.examples[far, j], views[j])
            yield j, aligned[j], field, other

    def masks(self, image, row, *, rest=False):
        masks = {}
        for j, point, field, other in self.fields(image, row):
            limit = self.limits[str(j)]
            regions = supported(field, limit)
            if not regions:
                continue
            local = regions[0.5]
            # An intact alternative should explain the observed changes better.
            tests = {
                "expected": True,
                "both": bool(supported(other, limit)),
                "closer": field.mean() <= other.mean(),
                "unexplained": float(other[local].mean())
                >= float(field[local].mean()) * 0.75,
            }
            if rest:
                outside = ~local
                consistent = (
                    outside.any() and field[outside].mean() <= self.limits[f"mean{j}"]
                )
                nearest = consistent and field[outside].mean() < other[outside].mean()
                typical = self.scene(image, row) <= self.limits["scene"]
                tests = {
                    "expected": True,
                    "rest": consistent and typical,
                    "preferred": nearest and typical,
                    "compact": nearest and typical and local.mean() < 0.1,
                    "isolated": nearest and typical and not supported(other, limit),
                }
            for fraction, region in regions.items():
                mask = project(region, point, self.code.radius, image.shape[:2])
                for name, keep in tests.items():
                    if keep:
                        key = f"{name}_{fraction}"
                        masks[key] = masks.get(key, False) | mask
        return masks
