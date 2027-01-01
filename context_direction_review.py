"""Fit two direction models and require photo-level agreement before recovery."""

import numpy as np

from context_bend import learn as learn_bend
from context_bend import patches, scores
from context_cells import collect, discover
from context_completion import support
from context_curve import predict as curves
from context_density import project
from context_direction import bodies, fit, orient
from context_tail import extension, predict, samples
from context_tail import learn as learn_tail


class DirectionReview:
    def __init__(self, train, valid, seeds=(42, 7)):
        if len(set(seeds)) != 2 or len(seeds) != 2:
            raise ValueError("Two distinct seeds required")
        self.layout = discover(train)
        self.shape = train.shape[1:3]
        views = [collect(x, self.layout, True, True) for x in (train, valid)]
        self.region = extension(views[0][0], self.layout[1])
        self.cutoff = support(views[0][0], self.layout[1])[2]
        self.models = {}
        for seed in seeds:
            direction = fit(bodies(views[0][0], self.region), seed)
            bank, held = [orient(direction, *view, self.region)[0] for view in views]
            tail = learn_tail(samples(bank, self.region), seed)
            bend = learn_bend(patches(bank, self.region)[0], seed)
            peak = scores(bend, patches(held, self.region)[0]).max()
            self.models[seed] = (
                direction,
                tail,
                samples(held, self.region),
                bend,
                peak,
            )

    def candidates(self, image, shape):
        view = collect(image[None], self.layout, True, True)
        if not view[1]:
            return {seed: [None, None] for seed in self.models}
        proposals = {}
        for seed, (direction, tail, valid, bend, peak) in self.models.items():
            tiles, sites, _ = orient(direction, *view, self.region)
            missing = predict(
                tail,
                valid,
                samples(tiles, self.region),
                sites,
                self.region,
                self.shape,
                self.cutoff,
            )[1][-1]
            x, rows = patches(tiles, self.region)
            bent = curves(
                x, sites, scores(bend, x) > peak, self.region, rows, self.shape
            )[1]
            proposals[seed] = [
                project(m[0], shape) if 0 in m else None for m in (missing, bent)
            ]
        return proposals

    def predict(self, image, shape, seed):
        if seed not in self.models:
            raise ValueError("Unknown primary model")
        proposals = self.candidates(image, shape)
        for i in (0, 1):
            if all(v[i] is not None and v[i].any() for v in proposals.values()):
                return proposals[seed][i]
        return np.zeros(shape, bool)
