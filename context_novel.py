"""Check whether an enlarged internal boundary belongs to a known component."""

import numpy as np

from context_core import bank
from context_edge import edges, search_edges
from context_zoom import prepare
from normal_parts.patch_search import PatchSearch


class Novel:
    def __init__(self, search, patterns):
        self.search = search
        self.patterns = patterns

    @classmethod
    def learn(cls, images):
        search = PatchSearch.learn(images)
        if search is None:
            return None
        data = prepare(images, search)
        if data is None or not (patterns := edges(bank(data))):
            return None
        return cls(search, patterns)

    def locate(self, im):
        v, mask = search_edges(self.patterns, im)
        if not mask.any():
            return 0.0, mask, 0.0
        y, x = np.where(mask)
        centers = self.search.locate(im)[:-1, :2]
        distance = np.linalg.norm(
            centers - [x.mean() + 0.5, y.mean() + 0.5], axis=1
        ).min()
        scale = self.search.outer * max(im.shape[:2]) / 192
        return v, mask, float(distance / scale)
