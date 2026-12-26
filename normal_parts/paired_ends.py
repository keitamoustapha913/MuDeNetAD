"""Use the opposite end of the same object to distinguish lost extensions from normal ends."""

import numpy as np

from .axial_detail import AxialDetail


def pair(views):
    if len(views) % 2:
        raise ValueError("Expected two opposite views per component")
    return np.concatenate([views, views[np.arange(len(views)) ^ 1]], axis=-1)


class PairedEnds(AxialDetail):
    paired = True

    def inputs(self, views):
        return pair(views)
