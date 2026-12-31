"""Recheck apparently complete inventories against learned axial appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import pose_exchange, pose_support
from .pose_shortfall import SEEDS


def complete(inventory, row):
    return all(
        tuple(sorted(q[0] for q in row[s])) == inventory
        and all(q[1] > 0 for q in row[s])
        for s in SEEDS
    )


def inspect(revision, support, image, row):
    model = revision.model
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for s, poses in pose_support.aligned(revision, image, row).items():
        sim = pose_support.scores(
            support.nets[s], support.mode, gray, poses, model.sizes, model.span
        )
        yield s, poses, sim


@dataclass
class Relabel:
    revision: object
    support: object
    limits: dict

    @classmethod
    def fit(cls, revision, support, images, rows):
        inventory = revision.model.inventory
        if support is None or len(set(inventory)) < 2:
            return None
        limits = {s: np.zeros(len(revision.model.sizes)) for s in SEEDS}
        seen = False
        for image, row in zip(images, rows, strict=True):
            if not complete(inventory, row):
                continue
            seen = True
            for s, poses, sim in inspect(revision, support, image, row):
                for q, scores in zip(poses, sim, strict=True):
                    k = q[0]
                    limits[s][k] = max(limits[s][k], scores.max() - scores[k])
        return cls(revision, support, limits) if seen else None

    def propose(self, image, row, *, calibrated=True):
        model = self.revision.model
        if not complete(model.inventory, row):
            return None
        pair = {}
        for s, poses, sim in inspect(self.revision, self.support, image, row):
            if sim.max(1).min() < self.support.limits[s]:
                return None
            pair[s] = []
            for q, scores in zip(poses, sim, strict=True):
                k = int(scores.argmax())
                if k != q[0]:
                    limit = self.limits[s][q[0]] if calibrated else 0
                    if scores[k] - scores[q[0]] <= limit:
                        return None
                pair[s].append((k, *q[1:]))
        if pose_exchange.evidence(model.inventory, pair) is None:
            return None
        return pair

    def predict(self, image, row, prior, seed):
        if prior.any() or (pair := self.propose(image, row)) is None:
            return prior
        return self.revision.model.predict(pair, prior, seed)
