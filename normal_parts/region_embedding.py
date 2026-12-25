"""Measure distributions of neighboring patches in learned material regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .patch_origin import inputs


def grid(image):
    x = cv.resize(image, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype(
        "f"
    )
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    details = [
        cv.resize(
            abs(g - cv.blur(g, (w, w))), x.shape[1::-1], interpolation=cv.INTER_AREA
        )
        for w in (3, 9, 23)
    ]
    return np.dstack((x, x / (x.sum(2, keepdims=True) + 1), *details))


@torch.no_grad()
def encode(origin, im, mode):
    if mode in ("neural", "input", "random"):
        z = (inputs(im) - origin.center) / origin.scale
        if mode == "input":
            return z
        return origin.net[:-1](torch.from_numpy(z)).numpy()
    if mode not in ("color", "texture"):
        raise ValueError(f"Unknown embedding {mode}")
    z = grid(im)
    return z if mode != "color" else z[:, :, :6]


def project(z, bank):
    center, scale, weight, phase = bank
    x = (z - center) / scale
    return np.cos(x @ weight + phase)


@dataclass
class Distribution:
    sites: np.ndarray
    bank: tuple
    mean: np.ndarray
    whiten: np.ndarray

    @classmethod
    def learn(cls, train, sites, seed):
        rng = np.random.default_rng(seed)
        center = train.mean(0)
        scale = train.std(0).clip(1e-5)
        d = len(center)
        weight = rng.standard_normal((d, 48)).astype("f") / np.sqrt(float(d)).astype(
            "f"
        )
        phase = rng.uniform(-np.pi, np.pi, 48).astype("f")
        bank = center, scale, weight, phase
        features = project(train, bank)
        mean = features.mean(0)
        cov = np.cov(features.T)
        eig, v = np.linalg.eigh(cov)
        whiten = (v / np.sqrt(eig + max(eig.mean() * 0.01, 1e-10))).astype("f")
        return cls(sites, bank, mean, whiten)

    def residuals(self, z):
        x = np.zeros((*self.sites.shape, len(self.mean)), "f")
        x[self.sites] = (project(z[self.sites], self.bank) - self.mean) @ self.whiten
        return x

    def fields(self, z):
        x = self.residuals(z)
        energy = np.sqrt(np.sum(x * x, 2))
        result = []
        for w in (5, 11, 19):
            mean = cv.blur(x, (w, w))
            coherent = np.sqrt(np.sum(mean * mean, 2))
            raw = cv.blur(energy, (w, w))
            result.extend([coherent, raw])
        return np.dstack(result) * self.sites[:, :, None]


@dataclass
class RegionEmbedding:
    origin: object
    mode: str
    groups: list
    limits: np.ndarray | None

    @classmethod
    def learn(cls, origin, train, val, seed, mode, *, merge=False):
        if not origin.active:
            return None
        if mode == "random":
            from copy import copy, deepcopy

            origin = copy(origin)
            origin.net = deepcopy(origin.net)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                for layer in origin.net:
                    if isinstance(layer, torch.nn.Linear):
                        layer.reset_parameters()
        rng = np.random.default_rng(seed)
        sites = [origin.labels == j for j in np.flatnonzero(origin.variable)]
        if not sites:
            return None
        data = [[] for _ in sites]
        for im in train:
            z = encode(origin, im, mode)
            for batch, mask in zip(data, sites, strict=True):
                x = z[mask]
                batch.append(x[rng.choice(len(x), 200)])
        if merge:
            # Merge only after sampling so both arms see identical descriptors.
            data = [[np.vstack(batch) for batch in data]]
            sites = [np.logical_or.reduce(sites)]
        models = [
            Distribution.learn(np.vstack(b), m, seed)
            for b, m in zip(data, sites, strict=True)
        ]
        obj = cls(origin, mode, models, None)
        obj.limits = np.max([obj.peaks(im) for im in val], 0)
        return obj

    def peaks(self, im):
        z = encode(self.origin, im, self.mode)
        return np.stack([m.fields(z).max((0, 1)) for m in self.groups])

    def score(self, im):
        z = encode(self.origin, im, self.mode)
        return np.maximum.reduce(
            [
                m.fields(z) / lim.clip(1e-5)
                for m, lim in zip(self.groups, self.limits, strict=True)
            ]
        )


def segment(field, shape, ratio):
    if field.max() <= 1:
        return np.zeros(shape, bool)
    _, labels = cv.connectedComponents(np.uint8(field > ratio))
    ids = np.unique(labels[field > 1])
    return cv.resize(np.float32(np.isin(labels, ids)), shape[::-1]) > 0.5
