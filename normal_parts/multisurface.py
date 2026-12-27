"""One shared patch network with separate normal statistics for recurring surfaces."""

import numpy as np

from . import cohort as c
from .habitat import descriptor, focus, sample, select_focus, summarize


def groups(images, count=4):
    grid = [descriptor(im) for im in images]
    labels, mean, sd = summarize(grid)
    _, weights = focus(labels, mean, sd)
    masks = [labels == i for i in np.argsort(-weights, kind="stable")[:count]]
    return [(sample(grid, mask), mask) for mask in masks]


def shared(banks, seeds):
    pairs = [c.train(banks, seed, "scaled") for seed in seeds]
    return list(zip(*pairs, strict=True))


def observations(x, models):
    out = []
    for pair, sub, around in models:
        opts = c.options(pair, sub, around, x[around])
        out.append(([v for v, _ in opts], opts[2][1]) if opts else ([0.0] * 3, None))
    return out


def select(values, cut, factor=0.9):
    # Compare connected evidence relative to the strongest good example of each surface.
    eligible = [
        i
        for i, (v, limit) in enumerate(zip(values, cut, strict=True))
        if select_focus(v, limit, factor=factor) is not None
    ]
    return max(eligible, key=lambda i: values[i][2] / max(1.0, cut[i][2]), default=None)


def predict(models, cut, image, prior):
    if prior.any():
        return prior
    opts = observations(descriptor(image), models)
    idx = select([v for v, _ in opts], cut)
    return prior if idx is None else c.outline(image, opts[idx][1])
