"""Align mobile parts by learning a common appearance across latent orientations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .compatibility import Compatibility
from .nested import CountNet
from .paired_direction import candidates, sample
from .paired_extent import PairedExtent, lengths
from .paired_extent import train as train_extent
from .paired_profiles import profiles


def prepare(x):
    y = x.astype("f")
    return (y - y.mean(1, keepdims=True)) / np.maximum(
        1, y.std((1, 2, 3), keepdims=True)
    )


def align(x, init):
    t = init
    for _ in range(10):
        scores = np.einsum("ijkl,kl->ij", x, t)
        best = scores.argmax(1)
        t = x[np.arange(len(x)), best].mean(0)
        t = (t + t[::-1]) / 2
    return t


def learn_template(train, rows, radius, seed):
    votes = np.stack(
        [candidates(im, row[:2], radius) for im, row in zip(train, rows, strict=True)]
    )
    x = prepare(votes.reshape(-1, *votes.shape[2:]))
    rng = np.random.default_rng(seed)
    ts = [
        align(x[::5], x[i, j])
        for i, j in zip(
            rng.integers(len(x), size=16),
            rng.integers(x.shape[1], size=16),
            strict=True,
        )
    ]
    return align(x, max(ts, key=np.linalg.norm))


def extent(values):
    z = cv.normalize(values, None, 0, 255, cv.NORM_MINMAX, dtype=cv.CV_8U)
    high = cv.threshold(z, 0, 1, cv.THRESH_OTSU)[1].ravel()
    if not high.any():
        return None
    ids = np.flatnonzero(high)
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    best = max(groups, key=len)
    return int(best[0]), int(best[-1] + 1)


def box(views, labels):
    typical = np.stack([np.median(views[labels == i], 0) for i in [0, 1]])
    diff = abs(typical[1] - typical[0])
    x = extent(diff.mean(0))
    if x is None:
        return None
    a, b = x
    y = extent(diff[:, a:b].mean(1))
    if y is None:
        return None
    c, d = y
    return a, c, b - a, d - c


@dataclass
class MovingLength:
    template: np.ndarray
    radius: float
    model: PairedExtent | None = None
    limit: float = 0.0
    evidence: dict | None = None
    surplus: object | None = None

    def observe(self, image, row):
        x = prepare(candidates(image, row[:2], self.radius))
        score = np.einsum("ijkl,kl->ij", x, self.template)
        angles = score.argmax(1) * 360 / score.shape[1]
        views, grid = sample(
            image, row[:2], self.radius, angles[:, None], compact=False
        )
        return views[:, 0], grid[:, 0], float(score.max(1).min())

    @classmethod
    def learn(cls, train, val, rows, seed, *, spare_limit=None):
        if rows["train"].shape[1] != 3:
            return None
        radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
        detector = cls(learn_template(train, rows["train"], radius, seed), radius)

        def collect(images, key):
            values = [
                detector.observe(im, row)
                for im, row in zip(images, rows[key], strict=True)
            ]
            return np.stack([v[0] for v in values]), min(v[2] for v in values)

        views, _ = collect(train, "train")
        held, detector.limit = collect(val, "val")
        with torch.random.fork_rng(devices=[]):
            codes = profiles(views)
            net = CountNet.discover(codes, seed)
            if net is None:
                return None
            labels, _ = net.identify(codes)
            bounds = box(views, labels)
            if bounds is None:
                return None
            network = train_extent(views, bounds, seed)
            if network is None:
                return None
        check = lengths(network, held)
        ordered = np.sort(check, 1)
        typical = np.median(ordered, 0).astype(int)
        gap = int(np.ptp(typical))
        # An erroneous orientation can truncate a normal profile almost entirely.
        # Estimate spread from the median residual instead of the extreme tail.
        tol = max(int(np.ceil(np.median(abs(ordered - typical)) * 3)), gap // 4)
        if gap <= 2 * tol or typical[0] <= 15 or typical[1] >= views.shape[-1]:
            return None
        modes = abs(lengths(network, views)[..., None] - typical).argmin(-1)
        relation = Compatibility.learn(modes, seed, exchangeable=True)
        if relation is None:
            return None
        detector.model = PairedExtent(network, typical, tol, bounds, relation)
        codes = abs(check[..., None] - typical).argmin(-1)
        pairs = np.stack(np.meshgrid(codes.ravel(), codes.ravel()), -1)
        detector.evidence = {
            "bounds": bounds,
            "typical": typical.tolist(),
            "tolerance": tol,
            "limit": detector.limit,
            "train": int(relation.accepts(modes).sum()),
            "val": int(relation.accepts(codes).sum()),
            "shuffled": float(relation.accepts(pairs).mean()),
        }
        if detector.evidence["val"] / len(val) <= detector.evidence["shuffled"]:
            return None
        if spare_limit is not None:
            from .moving_surplus import Surplus

            detector.surplus = Surplus.learn(views, modes, spare_limit)
        return detector

    def masks(self, image, row):
        views, grid, confidence = self.observe(image, row)
        observed = lengths(self.model.net, views[None])[0]
        repairs = self.model.intervals(observed)
        if not repairs:
            return {}
        raw = self.model.project(
            image.shape[:2], views, grid, observed, repairs, correct=False
        )
        corrected = self.model.project(
            image.shape[:2], views, grid, observed, repairs, correct=True
        )
        out = {"raw_axis": raw, "length": corrected}
        if confidence >= self.limit:
            out["supported"] = corrected
            if (observed < self.model.expected[0] - self.model.tolerance).any():
                out["individual"] = corrected
        return out
