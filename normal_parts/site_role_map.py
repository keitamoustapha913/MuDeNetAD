"""Identify the positions implicated by an overrepresented component type."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import peak_set
from .site_crowd import interiorvec
from .site_interior import centers


@torch.random.fork_rng(devices=[])
def fit_roles(pts, seed, shuffled=False):
    nn = torch.nn
    torch.manual_seed(seed)
    x = torch.Tensor(pts)
    n, k, _ = x.shape
    net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, k))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        batch = x[torch.randint(n, (64,))]
        order = torch.randperm(batch.size(0) * k)
        if shuffled:
            batch = batch.reshape(-1, 2)[order].reshape_as(batch)
        prob = net(batch + torch.randn_like(batch) * 0.08).softmax(-1)
        loss = (prob.sum(1) - 1).square().mean() + (prob * (1 - prob)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def labels(net, points):
    return net(torch.Tensor(points)).argmax(-1).numpy()


def distinct(roles):
    return (np.sort(roles, axis=-1) == np.arange(roles.shape[-1])).all(-1)


def samples(images, support):
    return [(im, centers(im, support)) for im in images]


def features(rows, count, radius):
    complete = [(im, p) for im, p in rows if len(p) == count]
    if not complete:
        return None, None
    return np.array([p for _, p in complete]), np.stack(
        [interiorvec(im, p, radius) for im, p in complete]
    ).astype("f")


@dataclass
class Roles:
    support: object
    region: np.ndarray
    positions: np.ndarray
    count: int
    center: np.ndarray
    scale: np.ndarray
    classifier: torch.nn.Module
    expected: int
    accuracy: float
    shuffled: float
    names = ("role_nearest", "role_learned")

    @classmethod
    def learn(cls, support, train, val, seed):
        if support is None or not len(train) or not len(val):
            return None
        rows = samples(train, support)
        count = int(np.bincount([len(p) for _, p in rows]).argmax())
        if count < 3:
            return None
        pts, a = features(rows, count, support.scale)
        checks, b = features(samples(val, support), count, support.scale)
        if (
            checks is None
            or len(pts) < 0.95 * len(train)
            or len(checks) < 0.95 * len(val)
        ):
            return None
        center, scale = a.mean((0, 1)), a.std((0, 1)).clip(0.01)
        a, b = (a - center) / scale, (b - center) / scale
        classifier, expected, accuracy = peak_set.analyze(a, b, seed)
        shuffled = peak_set.analyze(a, b, seed, True)[2]
        if (
            not 0 < min(expected, count - expected) < count / 2
            or accuracy < 0.95
            or accuracy <= shuffled
        ):
            return None
        # A common unit for both axes preserves the aspect ratio of the layout.
        origin = pts.mean((0, 1))
        unit = max(1, np.sqrt(pts.var((0, 1)).mean()))
        net = fit_roles((pts - origin) / unit, seed)
        for group in (pts, checks):
            if distinct(labels(net, (group - origin) / unit)).mean() < 0.95:
                return None
        region = peak_set.support(support.region.shape, pts, support.scale)
        # Extend labels past the learned envelope to avoid leaving a thin border
        # of the old alert. Faraway pixels keep their original decision.
        reach = cv.distanceTransform((~region).astype("uint8"), cv.DIST_L2, 5)
        y, x = np.where(reach <= support.scale)
        positions = np.full(region.shape, -1, np.int32)
        positions[y, x] = labels(net, (np.c_[x, y] - origin) / unit)
        return cls(
            support,
            region,
            positions,
            count,
            center,
            scale,
            classifier,
            expected,
            accuracy,
            shuffled,
        )

    @torch.no_grad()
    def surplus(self, im):
        pts = np.asarray(centers(im, self.support))
        if len(pts) != self.count:
            return None
        if not self.region[pts[:, 1], pts[:, 0]].all():
            return None
        roles = self.positions[pts[:, 1], pts[:, 0]]
        if not distinct(roles):
            return None
        x = interiorvec(im, pts, self.support.scale).astype("f")
        predicted = (
            self.classifier(torch.from_numpy((x - self.center) / self.scale))[:, 0] > 0
        )
        minority = (
            predicted.numpy() if self.expected < self.count / 2 else ~predicted.numpy()
        )
        if (
            not min(self.expected, self.count - self.expected)
            < minority.sum()
            < self.count
        ):
            return None
        return pts, roles, minority

    def options(self, im, prior):
        keep = [prior] * len(self.names)
        if prior.sum() < 0.9 * self.region.sum() or prior[self.region].mean() < 0.9:
            return keep
        _, components = cv.connectedComponents(prior.astype("uint8"))
        counts = np.bincount(components[self.region])
        main = counts[1:].argmax() + 1
        if counts[main] < 0.9 * max(self.region.sum(), (components == main).sum()):
            return keep
        evidence = self.surplus(im)
        if evidence is None:
            return keep
        pts, roles, minority = evidence
        y, x = np.where((components == main) & (self.positions >= 0))
        nearest = (((np.c_[x, y][:, None] - pts) ** 2).sum(2)).argmin(1)
        result = []
        for inside in (
            minority[nearest],
            np.isin(self.positions[y, x], roles[minority]),
        ):
            revised = prior.copy()
            revised[y, x] &= inside
            result.append(revised)
        return result
