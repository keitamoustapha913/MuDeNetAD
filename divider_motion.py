"""Reconstruct missing separator positions from other visible separators."""

import itertools
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from normal_parts import grid_instances as grid
from normal_parts import site_divider_context as context
from normal_parts.live_grid import restore, shrink


def strips(axes):
    radius = context.RADIUS
    for axis, (across, along) in enumerate((axes, axes[::-1])):
        for j in across[1:-1]:
            for start, end in itertools.pairwise(along):
                yield (
                    axis,
                    slice(2 * start, 2 * end),
                    slice(2 * j - radius, 2 * j + radius + 1),
                )


def centers(profiles):
    weights = profiles.astype("f") ** 2
    return (weights @ np.arange(weights.shape[-1], dtype="f")) / weights.sum(-1).clip(
        1e-6
    )


@torch.random.fork_rng(devices=[])
def fit_motion(training, seed):
    torch.manual_seed(seed)
    mean = centers(training).mean(0)
    data = torch.from_numpy(centers(training) - mean)
    n, k, m = data.shape
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(k * (m + 1), 64), nn.SiLU(), nn.Linear(64, k * m)
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)

    def decode(values, hidden):
        features = torch.cat(
            [values.masked_fill(hidden[..., None], 0), hidden[..., None].float()],
            dim=-1,
        )
        return net(features).view_as(values)

    for _ in range(500):
        batch = data[torch.randint(n, (64,))]
        hidden = torch.rand(64, k) < 0.2
        hidden[:, torch.randint(k, ())] = True
        loss = nn.functional.smooth_l1_loss(
            decode(batch, hidden)[hidden], batch[hidden]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    median = np.median(training, axis=0)
    reference = centers(median)

    @torch.no_grad()
    def predict(profiles, weak):
        obs = torch.from_numpy(centers(profiles) - mean)
        hidden = torch.from_numpy(weak)
        delta = decode(obs[None], hidden[None])[0].numpy() + mean - reference
        out = median.copy()
        grid_x = np.arange(out.shape[-1])
        for j in np.flatnonzero(weak):
            for section, d in zip(out[j], delta[j], strict=True):
                section[:] = np.interp(grid_x - d, grid_x, section)
        return out

    return predict


def fit_linear(training):
    from functools import lru_cache

    positions = centers(training).astype(float)
    median = np.median(training, axis=0)
    reference = centers(median)

    @lru_cache(maxsize=64)
    def regression(indices):
        hidden = np.zeros(positions.shape[1], bool)
        hidden[list(indices)] = True
        x = positions[:, ~hidden].reshape(len(training), -1)
        y = positions[:, hidden].reshape(len(training), -1)
        mean = x.mean(0)
        x = x - mean
        penalty = max(1e-6, len(x) * x.var(0).mean() / x.shape[1])
        weights = np.linalg.solve(
            x.T @ x + np.eye(x.shape[1]) * penalty, x.T @ (y - y.mean(0))
        )
        return mean, y.mean(0), weights

    def predict(profiles, weak):
        result = median.copy()
        if weak.all() or not weak.any():
            return result
        mean, offset, weights = regression(tuple(np.flatnonzero(weak)))
        estimate = (centers(profiles)[~weak].ravel() - mean) @ weights + offset
        delta = estimate.reshape(reference[weak].shape) - reference[weak]
        grid_x = np.arange(result.shape[-1])
        for j, shifts in zip(np.flatnonzero(weak), delta, strict=True):
            for section, d in zip(result[j], shifts, strict=True):
                section[:] = np.interp(grid_x - d, grid_x, section)
        return result

    return predict


def fit_mixture(training, validation, seed):
    from scipy.optimize import nnls

    median = np.median(training, axis=0)
    motion = fit_motion(training, seed)
    linear = fit_linear(training)
    direct = context.fit(training, seed)

    def options(view, hidden):
        return np.stack(
            [
                median,
                linear(view, hidden),
                motion(view, hidden),
                context.predict(direct, view, hidden),
            ]
        )

    target = []
    inputs = []
    for j in range(len(median)):
        hidden = np.arange(len(median)) == j
        for view in validation:
            inputs.append(options(view, hidden)[:, j].reshape(4, -1).T)
            target.append(view[j].ravel())
    inputs = np.vstack(inputs)
    target = np.concatenate(target)
    weights = nnls(inputs.astype(float), target.astype(float))[0]
    if not weights.sum():
        weights[0] = 1
    weights = (weights / weights.sum()).astype("f")

    def predict(view, hidden):
        return np.einsum("i,ijkl->jkl", weights, options(view, hidden))

    return predict, weights, options


@dataclass
class DividerReview:
    axes: list
    limit: float
    regions: list
    decode: object

    @classmethod
    def fit(cls, train, valid, seed):
        from normal_parts.area_landmarks import thumbnail

        if (
            grid.lattice(np.stack([thumbnail(im) for im in train]).mean(0), 0.07, 5)
            is None
        ):
            return None
        small = np.stack([shrink(im) for im in train])
        fit = grid.fit(small, np.stack([shrink(im) for im in valid]), seed)
        if fit is None:
            return None
        cfg = fit[1]
        axes = [np.asarray(a) for a in cfg["axes"]]
        regions = list(strips(axes))
        if not regions or any(
            x.start < 0 or x.stop > train.shape[1 if axis else 2]
            for axis, _, x in regions
        ):
            return None

        def views(images):
            return np.stack([context.profiles(im, regions) for im in images])

        decode, _, _ = fit_mixture(views(train), views(valid[::2]), seed)
        return cls(axes, cfg["limits"][2], regions, decode)

    def locate(self, image):
        small = shrink(image)
        gray = small.min(2)
        walls = grid.sections(small, self.axes)[1]
        weak = np.array([grid.strength(gray, w) < self.limit for w in walls])
        mask = np.zeros_like(gray)
        for missing, (l, t, r, b) in zip(weak, walls, strict=True):
            if missing:
                mask[t:b, l:r] = 1
        return weak, restore(mask, image.shape[:2])

    def predict(self, image, prior):
        if not prior.any():
            return prior
        weak, coarse = self.locate(image)
        if not np.array_equal(prior, coarse):
            return prior
        profiles = context.profiles(image, self.regions)
        recovered = self.decode(profiles, weak)
        result = context.outline(prior.shape, self.regions, weak, recovered)
        return result if result.any() else prior
