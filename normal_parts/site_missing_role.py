"""Predict the position of missing components from visible neighbors."""

from dataclasses import dataclass

import numpy as np
import torch

from .site_interior import centers


@torch.random.fork_rng(devices=[])
def fit(train, seed, linear=False):
    """Hide a random subset of each healthy group and predict its offsets."""
    nn = torch.nn
    torch.manual_seed(seed)
    x = torch.Tensor(train)
    k = x.shape[1]
    net = (
        nn.Linear(3 * k, 2 * k)
        if linear
        else nn.Sequential(
            nn.Linear(3 * k, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 2 * k),
        )
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        t = x[torch.randint(len(x), (128,))]
        obs = torch.rand((len(t), k, 1)) > 0.5
        b = torch.cat([t * obs, obs], 2).flatten(1)
        loss = ((net(b).view_as(t) - t) ** 2 * ~obs).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def complete(net, mean, scale, points, seen):
    if not seen.any():
        return mean.copy()
    delta = (points - mean) / scale
    x = np.concatenate([delta * seen[..., None], seen[..., None]], -1)
    result = (
        net(torch.Tensor(x.reshape(-1, mean.size + len(mean))))
        .numpy()
        .reshape(delta.shape)
    )
    return np.where(seen[..., None], points, result * scale + mean)


def locate(im, roles):
    pts = np.asarray(centers(im, roles.support), int).reshape(-1, 2)
    if len(pts) > roles.count:
        return None
    ids = roles.positions[pts[:, 1], pts[:, 0]]
    if not roles.region[pts[:, 1], pts[:, 0]].all() or len(np.unique(ids)) != len(pts):
        return None
    return pts, ids


def layouts(images, roles):
    rows = []
    for im in images:
        obs = locate(im, roles)
        if obs is not None and len(obs[0]) == roles.count:
            pts, ids = obs
            rows.append(pts[np.argsort(ids)])
    return np.asarray(rows)


def fractions(im, roles):
    region = roles.region
    ids = roles.positions[region]
    occupied = im[region].min(1) < roles.support.cut
    return np.bincount(ids, weights=occupied) / np.bincount(ids)


@dataclass
class Missing:
    roles: object
    mean: np.ndarray
    limits: np.ndarray
    models: tuple
    names = ("missing_partition", "missing_mean", "missing_linear", "missing_neural")

    @classmethod
    def learn(cls, roles, train, val, seed):
        if roles is None or not len(train) or not len(val):
            return None
        a = layouts(train, roles)
        if not len(a):
            return None
        mean = a.mean(0)
        limits = np.min(
            [fractions(im, roles) for images in (train, val) for im in images], axis=0
        )
        norm = (a - mean) / roles.support.scale
        return cls(
            roles,
            mean,
            limits,
            tuple(fit(norm, seed, linear) for linear in (True, False)),
        )

    def options(self, im, prior):
        keep = [prior] * len(self.names)
        roles = self.roles
        obs = locate(im, roles)
        if obs is None or len(obs[0]) == roles.count:
            return keep
        pts, ids = obs
        seen = np.zeros(roles.count, bool)
        seen[ids] = True
        if not (fractions(im, roles)[~seen] < self.limits[~seen]).all():
            return keep
        points = self.mean.copy()
        points[ids] = pts
        y, x = np.where(roles.region)
        free = im[y, x].min(1) >= roles.support.cut
        xy = np.c_[x, y]
        assignments = [roles.positions[y, x]]
        for layout in [
            points,
            *[
                complete(net, self.mean, roles.support.scale, points, seen)
                for net in self.models
            ],
        ]:
            assignments.append(((xy[:, None] - layout) ** 2).sum(2).argmin(1))
        result = []
        for tags in assignments:
            mask = np.zeros_like(prior)
            mask[y, x] = free & ~seen[tags]
            if mask.any():
                mask |= prior & (roles.positions < 0)
                result.append(mask)
            else:
                result.append(prior)
        return result
