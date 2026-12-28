"""Use learned occupancy when recurring centers establish a reliable layout."""

import numpy as np

from .site_mass import learn


def stationary(train, val, centers, seed):
    model = learn(train, centers, seed, regularize=True, chroma=True)
    valid = np.mean([np.all(model.predict(im)[0] == 1) for im in val])
    return model if valid >= 0.95 else None


def alternatives(im, model, prior, stain):
    if model is None:
        return [prior | stain] * 3
    occupied = model.predict(im)[2]
    return [
        prior | stain,
        (occupied if occupied.any() else prior) | stain,
        occupied | stain,
    ]
