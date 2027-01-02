"""Preserve finer spatial information when learning to verify overlay proposals."""

from dataclasses import dataclass

import numpy as np

from . import shared_overlay as base


@dataclass
class Vote:
    nets: list
    limit: float

    @classmethod
    def learn(cls, healthy, edits, seed, grid):
        nets = [
            base.train(
                np.maximum(healthy, 0), np.maximum(edits, 0), seed + i, grid=grid
            )
            for i in range(3)
        ]
        return cls(nets, max(base.review(nets, healthy)))

    def accept(self, fields):
        return base.review(self.nets, fields) > self.limit


def variants(net, validation, seed):
    """Keep the original calibration targets separate from additional examples."""
    first, targets = base.simulated(net, validation, seed + 4000)
    extra, _ = base.simulated(net, validation * 3, seed + 5000)
    return first, np.concatenate([first, extra]), targets


@dataclass
class Check(base.Check):
    votes: dict[str, Vote]
    methods = ("prior", "joint")
    compare = False

    @classmethod
    def fit_reviewers(cls, parts, net, crops, validation, seed):
        healthy = base.scores(net, crops + validation)
        first, expanded, targets = variants(net, validation, seed)
        level = max(range(-2, 5), key=lambda u: base.level_score(first, targets, u))
        votes = {}
        if cls.compare:
            votes["original"] = Vote.learn(healthy, first, seed, 10)
            votes["more"] = Vote.learn(healthy, expanded, seed, 10)
            votes["detail"] = Vote.learn(healthy, first, seed, 14)
        votes["joint"] = Vote.learn(healthy, expanded, seed, 14)
        return cls(
            parts,
            net,
            votes["joint"].nets,
            max(map(base.peak, healthy)),
            votes["joint"].limit,
            level,
            votes,
        )

    def decisions(self, fields):
        return [
            dict(zip(self.votes, row, strict=True))
            for row in zip(
                *(v.accept(fields) for v in self.votes.values()), strict=True
            )
        ]

    def patches(self, z, w, value):
        if any(value.values()):
            mask = base.outline(z, self.level, w)
            for name, accepted in value.items():
                if accepted:
                    yield name, mask


class Comparison(Check):
    compare = True
    methods = ("prior", "original", "more", "detail", "joint")


class Inspector(base.Inspector):
    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            base.previous.Inspector.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )
