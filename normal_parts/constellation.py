"""Discover repeatable spatial slots from unordered sets of colored components."""

from collections import Counter

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .occupancy import Occupancy


def chroma(im):
    a, b, c = cv.split(im)
    return cv.max(cv.max(a, b), c) - cv.min(cv.min(a, b), c)


def discover(train):
    sets = []
    cuts = []
    for im in train:
        cut, bw = cv.threshold(chroma(im), 0, 1, cv.THRESH_OTSU)
        _, _, stats, points = cv.connectedComponentsWithStats(bw)
        area = stats[1:, 4]
        sets.append(points[1:][area > 0.35 * area.max(initial=0)])
        cuts.append(cut)
    n, votes = Counter(map(len, sets)).most_common(1)[0]
    if n < 2 or votes < 0.9 * len(sets):
        return None
    return register([s for s in sets if len(s) == n]), float(np.median(cuts))


def register(sets):
    centers = sets[0]
    for _ in range(10):
        aligned = [s[linear_sum_assignment(cdist(centers, s))[1]] for s in sets]
        new = np.mean(aligned, axis=0)
        if np.allclose(new, centers):
            break
        centers = new
    return (np.min(aligned, axis=0) + np.max(aligned, axis=0)) / 2


def regions(shape, centers):
    from scipy.spatial import cKDTree

    tree = cKDTree(centers)
    spacing = np.median(tree.query(centers, k=2)[0][:, 1])
    y, x = np.indices(shape)
    dist, idx = tree.query(np.stack([x, y], -1))
    return np.where(dist < spacing / np.sqrt(2), idx, -1)


def measurements(im, cut, labels, n):
    bw = np.uint8(chroma(im) > cut)
    _, ids, stats, pts = cv.connectedComponentsWithStats(bw)
    areas = stats[1:, 4]
    x, y = np.rint(pts[1:]).astype(int).T
    slot = labels[y, x]
    values = np.zeros((n, 3), "f")
    for j in range(n):
        a = areas[slot == j]
        values[j] = a.sum(), a.max(initial=0), len(a)
    return values, slot, ids


class Constellation:
    @classmethod
    def learn(cls, train, val, seed):
        found = discover(train)
        if found is None:
            return None
        self = cls()
        centers, self.cut = found
        self.centers = centers
        self.labels = regions(train[0].shape[:2], centers)
        x = np.stack([self.measure(im)[0] for im in train])
        self.mass = np.median(x[:, :, 0], axis=0)
        if self.mass.min() <= 0:
            return None
        with torch.random.fork_rng(devices=[]):
            self.net = Occupancy.learn(x, seed)
            self.joint = Occupancy.learn(x, seed, joint=True)
        if any(
            any(opts[k].any() for k in ("slots", "joint"))
            for opts in map(self.options, val)
        ):
            return None
        return self

    def measure(self, im):
        return measurements(im, self.cut, self.labels, len(self.centers))

    @torch.no_grad()
    def options(self, im):
        x, slot, ids = self.measure(im)
        state = self.net(torch.from_numpy(x[None]))[0].argmax(1).numpy()
        ratio = x[:, 0] / self.mass
        control = np.where(ratio < 0.5, 1, np.where(ratio > 1.5, 2, 0))
        result = {}
        for key, y in [
            ("slots", state),
            ("joint", self.joint(torch.from_numpy(x[None]))[0].argmax(1).numpy()),
            ("mass", control),
        ]:
            missing = np.isin(self.labels, np.flatnonzero(y == 1))
            extra = np.isin(
                ids, np.flatnonzero(np.isin(slot, np.flatnonzero(y == 2))) + 1
            )
            result[key] = missing | extra
            result[key + "_all"] = np.isin(self.labels, np.flatnonzero(y))
        return result


class ConstellationInspector:
    """Replace global quantity scoring only for validated, repeated spatial slots."""

    def __init__(self, prior, detail, model):
        self.prior = prior
        self.detail = detail
        self.model = model

    @classmethod
    def learn(cls, prior, detail, train, val, seed):
        return cls(prior, detail, Constellation.learn(train, val, seed))

    def predict(self, im):
        if self.model is None:
            return self.prior.predict(im)
        mask = self.model.options(im)["joint"]
        if mask.any():
            return mask
        return self.detail.predict(im).get("absent_expanded", mask)
