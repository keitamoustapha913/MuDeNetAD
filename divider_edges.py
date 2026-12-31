"""Estimate both edges of an absent separator from other visible interfaces."""

from functools import lru_cache

import cv2 as cv
import numpy as np
import torch
from torch import nn

from divider_motion import DividerReview, centers, context, grid, shrink, strips
from normal_parts.area_landmarks import thumbnail


def thresholds(training):
    return (
        np.array(
            [
                cv.threshold(np.uint8(profiles.ravel() * 255), 0, 1, cv.THRESH_OTSU)[0]
                for profiles in training.swapaxes(0, 1)
            ]
        )
        / 255
    )


def bounds(profiles, levels):
    """Select the contiguous interval containing the brightest point."""
    active = profiles > levels[:, None, None]
    x = np.arange(profiles.shape[-1])
    peak = profiles.argmax(-1)[..., None]
    left = np.max(np.where((~active) & (x < peak), x + 1, 0), -1)
    right = np.min(np.where((~active) & (x > peak), x, len(x)), -1)
    return np.stack([left, right], -1).astype("f")


def descriptors(profiles, levels):
    mid = bounds(profiles, levels).mean(-1)
    return np.stack([centers(profiles) + 0.5, mid], axis=-1)


def fit_linear(x, y):
    @lru_cache(maxsize=64)
    def solve(indices):
        weak = np.zeros(x.shape[1], bool)
        weak[list(indices)] = True
        a = x[:, ~weak].reshape(len(x), -1).astype(float)
        b = y[:, weak].reshape(len(y), -1).astype(float)
        mu = a.mean(0)
        a -= mu
        penalty = max(1e-6, len(a) * a.var(0).mean() / a.shape[1])
        weights = np.linalg.solve(
            a.T @ a + np.eye(a.shape[1]) * penalty, a.T @ (b - b.mean(0))
        )
        return mu, b.mean(0), weights

    def predict(view, weak):
        if weak.all() or not weak.any():
            return y.mean(0)[weak]
        mu, center, weights = solve(tuple(np.flatnonzero(weak)))
        return ((view[~weak].ravel() - mu) @ weights + center).reshape(-1, *y.shape[2:])

    return predict


@torch.random.fork_rng(devices=[])
def fit_network(x, y, seed):
    torch.manual_seed(seed)
    mean = x.mean(0)
    base = y.mean(0)
    data = torch.from_numpy(x - mean).flatten(2)
    target = torch.from_numpy(y - base).flatten(2)
    n, k, d = data.shape
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(k * (d + 1), 64), nn.SiLU(), nn.Linear(64, k * d)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)

    def decode(view, hidden):
        inputs = torch.cat(
            [view.masked_fill(hidden[..., None], 0), hidden[..., None].float()], dim=-1
        )
        return net(inputs).view_as(view)

    for _ in range(500):
        index = torch.randint(n, (64,))
        hidden = torch.rand(64, k) < 0.2
        hidden[:, torch.randint(k, ())] = True
        loss = nn.functional.smooth_l1_loss(
            decode(data[index], hidden)[hidden], target[index][hidden]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(view, weak):
        obs = torch.from_numpy(view - mean).reshape(1, k, d)
        estimate = decode(obs, torch.from_numpy(weak[None])).numpy().reshape(base.shape)
        return (base + estimate)[weak]

    return predict


def width_weight(delta, target):
    """Minimize absolute width error on the unit interval by weighted median."""
    use = np.abs(delta) > 1e-8
    if not use.any():
        return 0.0
    values = target[use] / delta[use]
    weights = np.abs(delta[use])
    order = np.argsort(values)
    index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(np.clip(values[order[index]], 0, 1))


def with_width(edges, fixed, alpha):
    center = edges.mean(axis=-1, keepdims=True)
    width = fixed + alpha * (np.diff(edges, axis=-1) - fixed)
    return center + np.array([-0.5, 0.5]) * width


def fit_edges(training, validation, seed):
    levels = thresholds(training)
    x = descriptors(training, levels)
    y = bounds(training, levels)
    linear = fit_linear(x, y)
    neural = fit_network(x, y, seed)

    def candidates(profiles, weak):
        view = descriptors(profiles, levels)
        return linear(view, weak), neural(view, weak)

    # Fit the convex combination that minimizes healthy squared endpoint error.
    numerator = denominator = 0.0
    targets = bounds(validation, levels)
    fixed = np.median(np.diff(y, axis=-1), axis=0)
    widths = []
    for j in range(len(levels)):
        weak = np.arange(len(levels)) == j
        for profile, target in zip(validation, targets, strict=True):
            a, b = candidates(profile, weak)
            widths.append(
                [np.diff(z, axis=-1) - fixed[weak] for z in (a, b, target[weak])]
            )
            numerator += np.sum((target[weak] - a) * (b - a))
            denominator += np.sum((b - a) ** 2)
    weight = float(np.clip(numerator / max(denominator, 1e-12), 0, 1))

    left, right, truth = np.moveaxis(np.asarray(widths), 1, 0)
    alpha = width_weight(left + weight * (right - left), truth)

    def predict(profiles, weak):
        a, b = candidates(profiles, weak)
        return with_width(a + weight * (b - a), fixed[weak], alpha)

    return predict, weight, candidates, levels, alpha


def outline(shape, regions, weak, intervals):
    mask = np.zeros(shape, bool)
    for j, limits in zip(np.flatnonzero(weak), intervals, strict=True):
        axis, y, x = regions[j]
        view = (mask.T if axis else mask)[y, x]
        sides = cv.resize(
            limits.astype("f"), (2, len(view)), interpolation=cv.INTER_LINEAR
        )
        cols = np.arange(view.shape[1]) + 0.5
        inside = (cols >= sides[:, :1]) & (cols < sides[:, 1:])
        if not inside.any():
            return None
        view |= inside
    return mask


class EdgeReview(DividerReview):
    @classmethod
    def fit(cls, train, valid, seed):
        if (
            grid.lattice(np.stack([thumbnail(im) for im in train]).mean(0), 0.07, 5)
            is None
        ):
            return None
        fitted = grid.fit(
            np.stack([shrink(im) for im in train]),
            np.stack([shrink(im) for im in valid]),
            seed,
        )
        if fitted is None:
            return None
        cfg = fitted[1]
        axes = [np.array(a) for a in cfg["axes"]]
        regions = list(strips(axes))
        if not regions or any(
            x.start < 0 or x.stop > train.shape[1 if axis else 2]
            for axis, _, x in regions
        ):
            return None

        def views(images):
            return np.stack([context.profiles(im, regions) for im in images])

        decode, *_ = fit_edges(views(train), views(valid[::2]), seed)
        return cls(axes, cfg["limits"][2], regions, decode)

    def predict(self, image, prior):
        if not prior.any():
            return prior
        weak, coarse = self.locate(image)
        if not np.array_equal(prior, coarse):
            return prior
        edges = self.decode(context.profiles(image, self.regions), weak)
        result = outline(prior.shape, self.regions, weak, edges)
        return prior if result is None else result
