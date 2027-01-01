"""Confirm predicted chips using healthy score limits and nearby silhouettes."""

import numpy as np
import torch

from context_cells import collect
from context_chip import bodies, estimates, learn, localize
from context_density import project


def distances(bank, observed):
    a = bank.flatten(1)
    b = observed.flatten(1)
    active = a.any(0) | b.any(0)
    a, b = a[:, active], b[:, active]
    return torch.cat(
        [
            (x.sum(1, keepdim=True) + a.sum(1) - 2 * (x @ a.T)).amin(1)
            for x in b.split(256)
        ]
    )


class ChipReview:
    def __init__(self, train, valid, layout, seed):
        self.layout = layout
        self.bank = self.parts(train)[0]
        self.net = learn(self.bank, seed)
        held = self.parts(valid)[0]
        self.limit = float(estimates(self.net, held).sum((1, 2)).max())
        self.maximum = max(
            self.limit, float(estimates(self.net, self.bank).sum((1, 2)).max())
        )
        self.distance = float(distances(self.bank, held).max())

    def parts(self, images):
        tiles, sites = collect(images, self.layout, True, True)
        return (bodies(tiles, self.layout[1]) if sites else None), sites

    def options(self, images):
        x, sites = self.parts(images)
        if not sites:
            return [{}, {}, {}]
        shape = images.shape[1:3]
        probs = estimates(self.net, x)
        basic = localize(probs, self.limit, sites, shape)[0]
        maximum = localize(probs, self.maximum, sites, shape)[0]
        ids = torch.where(probs.sum((1, 2)) > self.limit)[0]
        if len(ids):
            close = distances(self.bank, x[ids]) <= self.distance
            probs[ids[close]] = 0
        confirmed = localize(probs, self.limit, sites, shape)[0]
        return [basic, maximum, confirmed]

    def predict(self, image, shape):
        masks = self.options(image[None])[2]
        return project(masks[0], shape) if 0 in masks else np.zeros(shape, bool)


class ChipInspector:
    """Only revisit an empty prediction or a tentative extension warning."""

    def __init__(self, inspector, review):
        self.inspector = inspector
        self.review = review

    @classmethod
    def fit(cls, train, valid, seed, confirmation):
        from context_complete_cells import CompleteCells

        inspector = CompleteCells(train, valid, seed, confirmation)
        return cls(inspector, ChipReview(train, valid, inspector.cells.layout, seed))

    def inspect(self, image, shape):
        route, mask = self.inspector.inspect(image, shape)
        if route in {"clear", "direction"}:
            chip = self.review.predict(image, shape)
            if chip.any():
                return "chip", chip
        return route, mask

    def predict(self, image, output_shape):
        return self.inspect(image, output_shape)[1]
