"""One-to-one matching of a grid of patches against a normal inventory."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def signature(x):
    # Fixed projections measure the distribution independently of patch order.
    projections = (
        np.random.default_rng(42).standard_normal((x.shape[-1], 12)).astype("f")
    )
    values = np.sort(np.ascontiguousarray(x) @ projections, axis=1)
    return values[:, ::4].reshape(len(x), -1)


def compare(cost, unique):
    if unique:
        rows, cols = linear_sum_assignment(cost)
        values = cost[rows, cols]
        return values, values[cols.argsort()]
    return cost.min(1), cost.min(0)


@dataclass
class Inventory:
    center: np.ndarray
    transform: np.ndarray
    train: np.ndarray
    signatures: np.ndarray
    distance: np.ndarray

    @classmethod
    def fit(cls, images):
        n, h, w, c = images.shape
        center = images.mean((0, 1, 2))
        x = images.reshape(n, h * w, c) - center
        values, axes = np.linalg.eigh(np.cov(x.reshape(-1, c).T))
        transform = (axes / np.sqrt(values.clip(9))).astype("f")
        train = x @ transform
        coord = np.indices((h, w)).reshape(2, -1).T
        distance = cdist(coord, coord, "sqeuclidean") / (h * w)
        return cls(center, transform, train, signature(train), distance)

    def evaluate(self, images):
        n, h, w, c = images.shape
        x = (images.reshape(n, h * w, c) - self.center) @ self.transform
        nearest = cdist(signature(x), self.signatures, "sqeuclidean").argmin(1)
        output = {}
        for i, j in enumerate(nearest):
            cost = cdist(x[i], self.train[j], "sqeuclidean") / c
            for key, penalty in [("free", 0.0), ("local", 1.0)]:
                joint = cost + penalty * self.distance
                for unique in [False, True]:
                    observed, expected = compare(joint, unique)
                    for suffix, scores in [
                        ("in", observed),
                        ("out", expected),
                        ("both", np.maximum(observed, expected)),
                    ]:
                        name = f"{key}_{'once' if unique else 'reuse'}_{suffix}"
                        output.setdefault(name, []).append(scores)
            output.setdefault("fixed", []).append(cost.diagonal())
        return {k: np.array(v).reshape(n, h, w) for k, v in output.items()}
