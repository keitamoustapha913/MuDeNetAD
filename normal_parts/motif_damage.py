"""Reconcile local material loss with surpluses in a moving inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from .mobile_sector import longest_gap, probabilities, project, radial_views
from .mobile_sector import train as train_gaps
from .nested import CountNet
from .patch_break import fit, patches
from .patch_search import PatchSearch, symmetric


def locate(im, template, count):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    field = cv.matchTemplate(g, template, cv.TM_CCOEFF_NORMED)
    center = (len(template) - 1) / 2
    points = []
    for _ in range(count + 1):
        _, score, _, (x, y) = cv.minMaxLoc(field)
        cv.circle(field, (x, y), round(0.7 * len(template)), -1, -1)
        points.append((x + center, y + center, score))
    return np.array(points)


def features(z):
    return np.concatenate([z.mean(-2), z.std(-2)], -1)


def band(profile, radius):
    ids = np.flatnonzero(profile > (profile.min() + profile.max()) / 2)
    if (
        not len(ids)
        or ids[0] == 0
        or ids[-1] == len(profile) - 1
        or np.any(np.diff(ids) > 1)
    ):
        return None
    return tuple(float((10 + i) * radius * 0.06) for i in (ids[0] - 1, ids[-1] + 1))


@dataclass
class MotifDamage:
    template: np.ndarray
    count: int
    radius: int

    @classmethod
    def learn(cls, train, val, seed):
        search = PatchSearch.learn(train)
        if search is None:
            return None
        return cls.from_search(search, train, val, seed)

    @classmethod
    def from_search(cls, search, train, val, seed):
        rows = [search.locate(im) for im in train]
        t, _ = fit(patches(train, rows))
        self = cls(
            symmetric(np.float32(t)).astype("uint8"),
            search.count,
            round(search.outer * max(train.shape[1:3]) / 192),
        )
        if self.radius <= 0:
            return None
        a, b = [
            tuple(map(np.stack, zip(*(self.observe(im) for im in ims), strict=True)))
            for ims in (train, val)
        ]
        return self.calibrate(a, b, seed)

    def observe(self, im):
        points = locate(im, self.template, self.count)
        return points, radial_views(im, points, self.radius)

    def calibrate(self, a, b, seed):
        z = a[1][:, : self.count].copy()
        held = b[1][:, : self.count]
        profile = np.median(z, axis=(0, 1, 2))
        self.bounds = band(profile, self.radius)
        if self.bounds is None:
            return None
        with torch.random.fork_rng(devices=[]):
            self.types = CountNet.discover(features(z), seed)
            if self.types is None:
                return None
            self.net = train_gaps(z, seed)
        labels, _ = self.types.identify(features(held))
        counts = np.eye(len(self.types.expected))[labels].sum(1)
        self.valid = int((counts == self.types.expected).all(1).sum())
        if self.valid < 0.95 * len(held):
            return None
        codes = features(z)
        self.bank = cKDTree(codes.reshape(-1, codes.shape[-1]))
        self.distance = float(self.bank.query(features(held))[0].max())
        self.train_spare = float(a[0][:, -1, 2].max())
        self.spare = float(b[0][:, -1, 2].max())
        self.floor = float(b[0][:, -2, 2].min())
        strengths = np.ptp(z, axis=-1)
        self.cut = float(0.4 * np.quantile(strengths, 0.01))
        self.gap = max(
            longest_gap(x < self.cut) for x in np.ptp(held, axis=-1).reshape(-1, 128)
        )
        self.mass = float(probabilities(self.net, held).sum(1).max())
        self.area = float(np.pi * (self.bounds[1] ** 2 - self.bounds[0] ** 2))
        return self

    def select_extra(self, distance, confidence, same_type):
        if distance.max() <= self.distance:
            return same_type
        if distance.argmax() == self.count and confidence > self.train_spare:
            # An unfamiliar but convincing spare need not implicate the other parts.
            return np.arange(len(distance)) == self.count
        return np.zeros(len(distance), bool)

    def options(self, shape, points, z):
        opts = {}
        if points[-1, 2] > self.spare:
            labels, _ = self.types.identify(features(z)[None])
            counts = np.bincount(labels[0], minlength=len(self.types.expected))
            extra = counts > self.types.expected
            if np.all(counts >= self.types.expected):
                mask = np.zeros(shape, bool)
                for p in points[extra[labels[0]]]:
                    mask |= project(shape, p, np.ones(128, bool), self.bounds)
                opts["unverified"] = mask
                distance = self.bank.query(features(z))[0]
                chosen = self.select_extra(distance, points[-1, 2], extra[labels[0]])
                if chosen.any():
                    opts["extra"] = (
                        mask
                        if chosen.sum() > 1
                        else project(
                            shape, points[chosen][0], np.ones(128, bool), self.bounds
                        )
                    )
        prob = probabilities(self.net, z[:-1])
        i = prob.sum(1).argmax()
        angles = prob[i] > 0.5
        strength = np.ptp(z[i], axis=-1)
        gap = longest_gap(angles & (strength < self.cut))
        if angles.any():
            opts["arc"] = project(shape, points[i], angles, self.bounds)
        return [
            float(prob[i].sum() - self.mass),
            gap - self.gap,
            float(points[i, 2] - self.floor),
            float(angles.mean()),
        ], opts

    def predict(self, im, prior):
        scores, opts = self.options(im.shape[:2], *self.observe(im))
        return opts.get(choose(scores, opts, prior.sum() / self.area), prior)


def choose(scores, opts, relative, mode="full"):
    mass, gap, match, fraction = scores
    if mode == "before":
        return None
    if mode == "unverified":
        return "unverified"
    if "extra" in opts and mode in ("full", "extra"):
        return "extra"
    if mode == "extra" or "arc" not in opts or mass <= 0:
        return None
    if mode == "neural":
        return "arc"
    if gap <= 0 or match < 0 or fraction > 2 / 3:
        return None
    if relative > 2 and fraction < 1 / 3:
        return None
    return "arc"
