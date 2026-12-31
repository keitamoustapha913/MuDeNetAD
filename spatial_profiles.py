"""Discover regions with similar learned responses to the same appearance probes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


@torch.no_grad()
def profiles(model, train):
    """Probe each position with the same bank of normal cells."""
    h, w, c = train.shape[1:]
    sample = train.reshape(-1, c)
    ids = np.random.default_rng(42).integers(len(sample), size=128)
    query = (torch.tensor(sample[ids], dtype=torch.float32) - model.mean) / model.std
    sites = torch.arange(h * w)
    context = torch.zeros(h * w, 8 * c)
    scores = torch.stack([model(y.expand(h * w, c), sites, context) for y in query], 1)
    return scores.numpy().reshape(h, w, -1)


def regions(data, k=4):
    cv.setRNGSeed(42)
    blurred = cv.GaussianBlur(data, (5, 5), 1)
    _, labels, _ = cv.kmeans(
        blurred.reshape(-1, data.shape[-1]).astype("f"),
        k,
        None,
        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 100, 1e-4),
        5,
        cv.KMEANS_PP_CENTERS,
    )
    return labels.reshape(data.shape[:2])


def describe(x, mask):
    a = x[:, mask, :]
    return np.concatenate(
        [a.mean(1), a.std(1), *np.quantile(a, [0.1, 0.5, 0.9], axis=1)], 1
    )


@dataclass
class Distribution:
    mean: np.ndarray
    std: np.ndarray
    precision: np.ndarray

    @classmethod
    def fit(cls, x):
        mean = x.mean(0)
        std = x.std(0).clip(0.0005)
        cov = np.cov(((x - mean) / std).T)
        return cls(mean, std, np.linalg.inv(cov + np.eye(len(cov)) * 0.15))

    def score(self, x):
        t = (x - self.mean) / self.std
        return ((t @ self.precision) * t).sum(1)


def measure(labels, train, valid, query, margin):
    """Fit on normal train, then calibrate each area on healthy validation."""
    scores = []
    for i in range(labels.max() + 1):
        dist = cv.distanceTransform(np.uint8(labels == i), cv.DIST_L2, 5)
        mask = dist > margin * dist.max()
        model = Distribution.fit(describe(train, mask))
        limit = model.score(describe(valid, mask)).max()
        scores.append(model.score(describe(query, mask)) / max(limit, 1e-8))
    return np.stack(scores, 1)


def project(labels, row, shape):
    return cv.resize(np.float32(row[labels] > 1), shape[::-1]) > 0.5
