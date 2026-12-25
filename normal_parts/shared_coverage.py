"""Discover regions that exchange material and reconstruct their common footprint."""

from dataclasses import dataclass
from itertools import combinations

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import PatchOrigin, inputs


def features(im):
    x = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return np.dstack(
        [
            x / 128 - 1,
            *[
                cv.resize(
                    abs(g - cv.blur(g, (s, s))),
                    x.shape[1::-1],
                    interpolation=cv.INTER_AREA,
                )
                / 16
                for s in [3, 9]
            ],
        ]
    )


def fit(seed, mask, train, steps=600):
    """Distill coarse position labels into a classifier with no position inputs."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        x = torch.from_numpy(np.stack([features(im) for im in train[::4]])).reshape(
            -1, 5
        )
        y = torch.tensor(mask).float().ravel()
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(steps):
            s = torch.randint(len(x), (2048,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[s]).flatten(), y[s % len(y)]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def visible(net, im):
    return net(torch.from_numpy(features(im))).numpy()[:, :, 0] >= 0


def pair(labels, maps):
    """Minimize the fraction of patch disagreements left after merging two roles."""
    roles = np.unique(labels).tolist()
    if len(roles) <= 2:
        return None
    best = None
    tied = False
    for ids in combinations(roles, 2):
        area = np.isin(labels, ids)
        observed = maps[:, area]
        errors = (observed != labels[area]).sum()
        if errors == 0:
            continue
        loss = (~np.isin(observed, ids)).sum() / errors
        if best is None or loss < best[0]:
            best = (float(loss), ids)
            tied = False
        elif loss == best[0]:
            tied = True
    return best if best and not tied and best[0] < 0.5 else None


def counts(labels, maps, ids):
    outside = ~np.isin(maps, ids)
    return np.column_stack([outside[:, labels == j].sum(1) for j in ids])


@dataclass
class SharedCoverage:
    origin: PatchOrigin
    ids: tuple
    remaining: float
    limits: np.ndarray
    net: nn.Module
    frequency: np.ndarray

    @classmethod
    def learn(cls, origin, train, val, seed):
        if not origin.active:
            return None

        def classify(images):
            return np.stack([origin.measure(inputs(im))[0] for im in images])

        maps = classify(train)
        result = pair(origin.labels, maps)
        if result is None:
            return None
        remaining, ids = result
        losses = counts(origin.labels, np.concatenate((maps, classify(val))), ids)
        net = fit(seed, np.isin(origin.labels, ids), train)
        frequency = np.mean([visible(net, im) for im in train], axis=0)
        return cls(origin, ids, remaining, losses.max(0), net, frequency)

    def proposals(self, image):
        labels = self.origin.labels
        observed = self.origin.measure(inputs(image))[0]
        losses = counts(labels, observed[None], self.ids)[0]
        if not (losses > self.limits).all():
            return {}
        present = [(observed[labels == j] == j).mean() for j in self.ids]
        if min(present) <= 0.5:
            return {}
        coarse = np.isin(labels, self.ids) & ~np.isin(observed, self.ids)
        nearby = (
            cv.dilate(
                np.uint8(coarse), cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
            )
            > 0
        )
        missing = nearby & ~visible(self.net, image)

        def up(mask):
            return cv.resize(np.float32(mask), image.shape[1::-1]) > 0.5

        return {
            k: up(m)
            for k, m in {
                "coarse": coarse,
                "separate": (observed != labels) & np.isin(labels, self.ids),
                "median": missing & (self.frequency > 0.5),
                "wide": missing & (self.frequency > 0.1),
                "joint": missing & (self.frequency > 0.25),
            }.items()
            if m.any()
        }


@dataclass
class CoverageDetector:
    prior: object
    model: SharedCoverage | None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .pixel_context import PixelDetector

        prior = PixelDetector.learn(train, val, seed)
        origin = PatchOrigin.learn(train, val, seed)
        return cls(prior, SharedCoverage.learn(origin, train, val, seed))

    def predict(self, image):
        if self.model is not None:
            result = self.model.proposals(image)
            if "joint" in result:
                return result["joint"]
        return self.prior.predict(image)
