"""Verify extended surface changes across rotations of learned component crops."""

from dataclasses import dataclass

import numpy as np
from torch import nn

from .site_bruise import crops, project
from .site_film import Locations, film_scores, film_train, mass, overlay, views


def confirm(net, tile, first, limit):
    """Trigger on the original crop and average the aligned scores for its outline."""
    if mass(first) <= limit:
        return None
    rotated = np.stack([np.rot90(tile, i) for i in range(1, 4)])
    fields = film_scores(net, rotated)
    return np.mean([first, *[np.rot90(a, -i) for i, a in enumerate(fields, 1)]], axis=0)


def reconcile(prior, proposal):
    if not prior.any():
        return proposal
    if (proposal & prior).sum() > prior.sum() / 2:
        return proposal
    return prior


@dataclass
class Overlay:
    net: nn.Module
    locations: Locations
    limit: float

    @classmethod
    def learn(cls, crowd, train, validation, seed):
        if not len(train) or not len(validation):
            return None
        tp, a = views(crowd, train)
        vp, b = views(crowd, validation)
        locations = Locations.fit(tp, vp)
        if locations is None:
            return None
        net = film_train(a, seed)
        trusted = tp[:, :-1, 2].ravel() >= vp[:, :-1, 2].min()
        healthy = max(
            mass(film_scores(net, a))[trusted].max(initial=0),
            mass(film_scores(net, b)).max(),
        )
        rng = np.random.default_rng(seed)
        edited = np.stack([overlay(c, rng)[0] for c in b.reshape(-1, 96, 96, 3)])
        limit = max(healthy, np.percentile(mass(film_scores(net, edited)), 10))
        return cls(net, locations, float(limit))

    def predict(self, crowd, image, prior):
        points = np.column_stack(crowd.detector.locate(image))
        keep = self.locations.accepts(points[:-1])
        if not keep.any():
            return prior
        tiles = crops(image, points, crowd.radius)[keep]
        fields = film_scores(self.net, tiles)
        proposal = np.zeros_like(prior)
        for point, tile, first in zip(points[:-1][keep], tiles, fields, strict=True):
            field = confirm(self.net, tile, first, self.limit)
            if field is not None:
                proposal |= project(field, point, crowd.radius, prior.shape)
        return reconcile(prior, proposal)
