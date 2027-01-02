"""Give fine surface checks a chance after reviewing coarse warnings."""

from dataclasses import dataclass

import numpy as np

from .shared_loose_patch import Loose
from .shared_surface_extent import Extent
from .shared_surface_rank import Rank
from .shared_surface_swap import Swap
from .shared_tile_review import Inspector as Previous


def agree(a, b):
    """Require Dice above one half between two predictions."""
    return 4 * np.count_nonzero(a & b) > np.count_nonzero(a) + np.count_nonzero(b)


@dataclass
class Check:
    loose: Loose
    extent: Extent

    @classmethod
    def learn(cls, images, valid, seed):
        """Refit the contributing detectors for a standalone comparison."""
        loose = Loose.learn(images, valid, seed)
        if loose is None:
            return None
        swap = Swap.learn(images, valid, seed)
        rank = Rank.learn(swap, images, valid, seed) if swap else None
        extent = Extent.learn(rank, images, valid, seed) if rank else None
        return cls(loose, extent) if extent else None

    @classmethod
    def reuse(cls, base):
        loose = extent = None
        while base is not None:
            if isinstance(getattr(base, "loose", None), Loose):
                loose = base.loose
            if isinstance(getattr(base, "extent", None), Extent):
                extent = base.extent
            if loose and extent:
                return cls(loose, extent)
            base = getattr(base, "base", getattr(base, "previous", None))
        return None

    @staticmethod
    def select(prior, fine):
        if agree(prior, fine["joint"]) and agree(fine["statistical"], fine["neural"]):
            return fine["joint"]
        return prior

    def options(self, image, prior):
        blank = np.zeros_like(prior)
        fine = self.loose.options(image, blank)
        proposal = fine["joint"]
        retry = prior
        if not prior.any():
            retry = proposal | self.extent.options(image, blank)["learned"]
        overlap = proposal if agree(prior, proposal) else retry
        joint = self.select(prior, fine) if prior.any() else retry
        return {"prior": prior, "retry": retry, "overlap": overlap, "joint": joint}


@dataclass
class Inspector:
    base: Previous
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = Previous.learn(sources, images, valid, seed)
        return cls(base, Check.reuse(base))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
