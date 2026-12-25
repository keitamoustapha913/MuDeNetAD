"""Estimate contact confidence from the strength and breadth of a response peak."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


def features(responses, *, hide=False):
    """Use peak and fifth strongest sample, optionally excluding the dominant peak."""
    z = np.asarray(responses, dtype=float)
    if z.ndim != 2 or z.shape[1] < 22 or not np.isfinite(z).all():
        raise ValueError("Expected finite contact profiles")
    if hide:
        distance = abs(np.arange(z.shape[1]) - z.argmax(1)[:, None])
        z = np.where(distance < 9, -np.inf, z)
    return np.sort(z, axis=1)[:, [-1, -5]]


def logistic(x, y):
    """Fit a ridge-regularized logistic readout, including a bias term."""
    a = np.column_stack([x, np.ones(len(x))])
    w = np.zeros(a.shape[1])
    for _ in range(20):
        p = expit(a @ w)
        hessian = a.T @ ((p * (1 - p))[:, None] * a) + np.eye(len(w))
        w -= np.linalg.solve(hessian, a.T @ (p - y) + w)
    return w


@dataclass
class Confidence:
    weights: np.ndarray
    cutoff: float

    @classmethod
    def learn(cls, train, val, *, peak_only=False):
        x = np.vstack([features(train), features(train, hide=True)])
        if peak_only:
            x = x[:, :1]
        weights = logistic(x, np.repeat([1, 0], len(train)))
        model = cls(weights, 0.0)
        model.cutoff = min(0.0, float(np.quantile(model.score(features(val)), 0.01)))
        return model

    def score(self, values):
        return values[:, : len(self.weights) - 1] @ self.weights[:-1] + self.weights[-1]

    def missing(self, values):
        """Apply the readout only to the weak side of a one-sided contact alarm."""
        return bool(self.score(values)[values[:, 0].argmin()] < self.cutoff)
