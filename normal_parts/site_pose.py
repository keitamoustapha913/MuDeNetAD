"""Learn which site displacements agree with the motion of the whole carrier."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .peak_set import gradient, scan
from .site_set import Occupancy


def offsets_for(c, rows):
    return np.stack([v[cdist(c, v[: len(c), 1:]).argmin(1), 1:] - c for v in rows])


def project(xy, off, w):
    w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
    u = xy - (xy * w).sum(1, keepdim=True)
    v = torch.stack([-u[:, :, 1], u[:, :, 0]], 2)
    den = (w * u.square()).sum((1, 2), keepdim=True).clamp_min(1e-6)
    return (w * off).sum(1, keepdim=True) + (
        (w * u * off).sum((1, 2), keepdim=True) * u
        + (w * v * off).sum((1, 2), keepdim=True) * v
    ) / den


def estimate(net, xy, off):
    pred = torch.zeros_like(off)
    for _ in range(3):
        diff = torch.linalg.norm(pred - off, dim=2, keepdim=True)
        w = net(diff * 10).sigmoid()
        pred = project(xy, off, w)
    return pred


def fit(c, tr, s, steps=250):
    torch.manual_seed(s)
    unit = np.median(np.sort(cdist(c, c), axis=1)[:, 1])
    xy = torch.tensor((c - c.mean(0)) / unit, dtype=torch.float32)
    offsets = torch.tensor(offsets_for(c, tr) / unit, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(1, 12), nn.SiLU(), nn.Linear(12, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(steps):
        a = offsets[torch.randint(len(offsets), (64,))]
        angle, scale = (torch.rand(2, 64, 1, 1) - 0.5) * 0.2
        delta = (
            torch.rand(64, 1, 2) * 0.32
            - 0.16
            + angle * torch.stack([-xy[:, 1], xy[:, 0]], 1)
            + scale * xy
        )
        shift = a + delta
        bad = torch.rand(64, len(c), 1) < 0.12
        x = torch.where(bad, torch.randn_like(a) * 0.5, shift)
        loss = nn.functional.smooth_l1_loss(estimate(net, xy, x), delta, beta=0.02)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), unit, xy


def align(occ, m):
    shape = occ.labels.shape[::-1]
    if not np.isfinite(m).all() or np.linalg.det(m[:, :2]) <= 0:
        return occ
    labels = cv.warpAffine(
        occ.labels.astype(np.uint16),
        m,
        shape,
        flags=cv.INTER_NEAREST,
        borderMode=cv.BORDER_REPLICATE,
    )
    outside = (
        cv.warpAffine(
            occ.outside.astype(np.uint8),
            m,
            shape,
            flags=cv.INTER_NEAREST,
            borderValue=1,
        )
        > 0
    )
    if labels.max() != len(occ.typical):
        return occ
    return Occupancy(
        occ.table, labels, outside, occ.typical * np.linalg.det(m[:, :2]), occ.net
    )


@dataclass
class Pose:
    centers: np.ndarray
    radius: int
    net: nn.Module
    unit: float
    xy: torch.Tensor

    @classmethod
    def learn(cls, train, centers, radius, seed):
        rows = [scan(gradient(im), radius, len(centers)) for im in train]
        with torch.random.fork_rng(devices=[]):
            return cls(centers, radius, *fit(centers, rows, seed))

    @torch.no_grad()
    def locations(self, rows, method="learned"):
        offsets = offsets_for(self.centers, rows)
        x = torch.tensor(offsets / self.unit, dtype=torch.float32)
        if method == "uniform":
            result = project(self.xy, x, torch.ones_like(x[:, :, :1]))
        elif method == "learned":
            result = estimate(self.net, self.xy, x)
        else:
            raise ValueError(method)
        return self.centers + result.numpy() * self.unit

    def matrix(self, observed):
        # Fit rotation, uniform scale and translation, including for collinear sites.
        p = self.centers - self.centers.mean(0)
        denom = np.sum(p * p)
        x, y = (observed - observed.mean(0)).T
        a = (p[:, 0] @ x + p[:, 1] @ y) / denom
        b = (p[:, 0] @ y - p[:, 1] @ x) / denom
        linear = np.array([[a, -b], [b, a]])
        return np.column_stack(
            (linear, observed.mean(0) - linear @ self.centers.mean(0))
        )

    def predict(self, occ, im):
        row = scan(gradient(im), self.radius, len(self.centers))
        mat = self.matrix(self.locations([row])[0])
        return align(occ, mat).predict(im)[2]


def eligible(previous, fixed, moved):
    """Retain unrelated warnings and require an alarm under both layouts."""
    return previous == fixed and fixed > 0 and moved > 0


@dataclass
class Review:
    pose: Pose
    occupancy: Occupancy

    @classmethod
    def learn(cls, train, val, seed):
        from .site_mass import learn
        from .site_route import discover_route

        route, pop, centers = discover_route(train, val)
        if route != "stationary":
            return None
        return cls(
            Pose.learn(train, centers, pop.radius, seed),
            learn(train, centers, seed, True, True),
        )

    def refine(self, im, prior):
        fixed = self.occupancy.predict(im)[2]
        if not prior.any() or fixed.sum() != prior.sum():
            return prior
        moved = self.pose.predict(self.occupancy, im)
        return moved if eligible(prior.sum(), fixed.sum(), moved.sum()) else prior
