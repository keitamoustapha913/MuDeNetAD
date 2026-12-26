"""Combine independently learned mobile masks by their median pairwise agreement."""

import numpy as np

STARTS = (42, 7, 13, 31, 17, 23)


def vote(masks, factors=None):
    if len(masks) != 6 or any(
        m.dtype != bool or m.shape != masks[0].shape for m in masks
    ):
        raise ValueError("Expected six aligned binary masks")
    overlap = np.eye(len(masks))
    for i, a in enumerate(masks):
        for j, b in enumerate(masks[:i]):
            area = np.count_nonzero(a | b)
            similarity = np.count_nonzero(a & b) / area if area else 1.0
            overlap[i, j] = overlap[j, i] = similarity
    weights = np.median(overlap, axis=1)
    if not weights.any():
        weights.fill(1.0)
    if factors is not None:
        if (
            np.shape(factors) != (6,)
            or not np.isfinite(factors).all()
            or np.min(factors) <= 0
        ):
            raise ValueError("Invalid reliability weights")
        weights *= factors
    result = sum(w * m for w, m in zip(weights, masks, strict=True))
    return result >= 0.4 * weights.sum() - 1e-8


class AgreementInspector:
    def __init__(self, models):
        self.models = models
        self.route = models[0].route
        if any(m.route != self.route for m in models):
            raise ValueError("Inconsistent learned routes")

    @classmethod
    def learn(cls, train, val, seed):
        from .paired_detail import DetailInspector

        models = [DetailInspector.learn(train, val, seed)]
        if models[0].route == "mobile":
            models.extend(
                DetailInspector.learn(train, val, (seed + other - STARTS[0]) % 2**32)
                for other in STARTS[1:]
            )
        return cls(models)

    def predict(self, image):
        if self.route != "mobile":
            return self.models[0].predict(image)
        return vote([model.predict(image) for model in self.models])
