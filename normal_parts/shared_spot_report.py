"""Check whether color and contrast together improve local mark detection."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import torch

from .shared_blends import Blends, select
from .shared_contact_path_report import evaluate
from .shared_portions import Portions
from .shared_relief import Inspector
from .shared_spot import Spot


@dataclass
class Comparison:
    direct: Spot
    reduced: Spot

    @classmethod
    def fit(cls, images, valid, seed):
        regions = select(images, Blends.learn(images, valid, seed))
        parts = Portions.learn(regions, images, valid, seed)
        direct = Spot.learn(parts, images, valid, seed)
        if direct is None:
            return None
        return cls(direct, Spot.learn(parts, images, valid, seed, reduced=True))

    def options(self, image, prior):
        direct = self.direct.options(image, prior)
        return {
            "prior": prior,
            "reduced": self.reduced.options(image, prior)["joint"],
            **direct,
        }


def run(roots, seed, cache=None):
    evaluate(roots, seed, cache, "shared_relief", Inspector, Comparison.fit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
