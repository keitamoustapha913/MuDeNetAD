"""Discover groups whose members predict each other's normal variation."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .shared_atlas import patches

SIDE = 24
GROUPS = 36


def describe(image):
    # Exclude the atlas's local residual. It contains neighboring cell colors.
    return torch.from_numpy(patches(image, SIDE)[:, :6].copy())


def reconstruct(x, w):
    """Pool each slot without its query cell in O(cells * slots) per feature."""
    own = w.square().sum(1, keepdim=True)
    total = w @ (w.T @ x) - x * own
    return total / (w @ w.sum(0)[:, None] - own).clamp_min(0.01)


def fit(x, seed, groups=GROUPS, steps=250):
    rng = torch.Generator().manual_seed(seed)
    logits = (torch.randn(x.shape[1], groups, generator=rng) * 0.1).requires_grad_()
    opt = torch.optim.Adam([logits], lr=0.12)
    for _ in range(steps):
        batch = x[torch.randint(len(x), (12,), generator=rng)]
        loss = (batch - reconstruct(batch, logits.softmax(-1))).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return logits.detach().softmax(-1)


def links(w, exclude=None):
    weights = w @ w.T
    weights.fill_diagonal_(0)
    if exclude is not None:
        weights[exclude] = 0
    return weights / weights.sum(1, keepdim=True).clamp_min(0.01)


@dataclass
class Normal:
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def learn(cls, train):
        return cls(train.mean(0), train.std(0).clamp_min(0.03))

    def apply(self, x):
        return (x - self.mean) / self.scale


@dataclass
class Detector:
    weights: torch.Tensor
    scale: torch.Tensor
    peak: float
    boundary: float

    def scores(self, x):
        return ((x - self.weights @ x) / self.scale).square().mean(-1)

    @classmethod
    def calibrate(cls, train, valid, weights):
        scale = (train - weights @ train).square().mean(0).sqrt().clamp_min(0.1)
        result = cls(weights, scale, 0, 0)
        scores = result.scores(valid)
        result.peak = float(scores.max())
        result.boundary = float(scores.quantile(0.995))
        return result

    def mask(self, scores, shape):
        warning = (scores > self.boundary) & (scores.max() > self.peak)
        return (
            cv.resize(
                warning.reshape(SIDE, SIDE).byte().numpy(),
                shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )


def regions(scores, baseline):
    ratio = (scores / baseline).reshape(SIDE, SIDE).numpy()
    _, labels = cv.connectedComponents((ratio > 1).astype("B"))
    mass = np.bincount(labels.ravel(), weights=np.log(np.maximum(1, ratio)).ravel())
    mass[0] = 0
    return mass[labels].reshape(-1)


@dataclass
class Connected:
    detector: Detector
    baseline: torch.Tensor
    limit: float

    @classmethod
    def calibrate(cls, detector, train, valid):
        baseline = detector.scores(train).quantile(0.99, dim=0).clamp_min(0.01)
        limit = max(regions(s, baseline).max() for s in detector.scores(valid))
        return cls(detector, baseline, float(limit))

    def scores(self, x):
        return torch.from_numpy(
            np.stack([regions(s, self.baseline) for s in self.detector.scores(x)])
        )

    def mask(self, scores, shape):
        return (
            cv.resize(
                (scores > self.limit).byte().reshape(SIDE, SIDE).numpy(),
                shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )


@dataclass
class Inspector:
    normal: Normal
    membership: torch.Tensor
    detector: Connected

    @classmethod
    def learn(cls, images, valid, seed):
        train = torch.stack([describe(im) for im in images[:96]])
        normal = Normal.learn(train)
        x = normal.apply(train)
        y = normal.apply(torch.stack([describe(im) for im in valid]))
        w = fit(x, seed)
        detector = Detector.calibrate(x, y, links(w))
        return cls(normal, w, Connected.calibrate(detector, x, y))

    def predict(self, image):
        scores = self.detector.scores(self.normal.apply(describe(image))[None])[0]
        return self.detector.mask(scores, image.shape[:2])
