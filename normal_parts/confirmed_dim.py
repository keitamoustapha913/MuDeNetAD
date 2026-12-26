"""Require dim material to remain visible after changing the viewing direction."""

import json
import lzma
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .density_inspector import DensityInspector
from .dim_conflict import confident, resolve
from .dim_repetition import DimRepetition
from .patch_balance_results import read
from .turned_repetition import TurnedRepetition
from .warning_cache import score, verified_masks


def confirm(original, turned):
    _, labels = cv.connectedComponents(np.uint8(original))
    keys = np.unique(labels[turned])
    return np.isin(labels, keys[keys != 0])


@dataclass
class ConfirmedDim:
    original: DimRepetition
    turned: TurnedRepetition

    @classmethod
    def learn(cls, train, val, seed):
        original = DimRepetition.learn(train, val, seed)
        if original is None:
            return None
        turned = TurnedRepetition(
            original.net, original.area, original.limits["brightness"]
        )
        for split, images in (("train", train), ("val", val)):
            maxima = np.zeros(3)
            for image in images:
                for _, scores in turned.parts(image):
                    maxima = np.maximum(maxima, scores)
            turned.limits[split] = maxima.tolist()
        return cls(original, turned)

    def predict(self, image):
        proposal = confident(self.original, image)
        if not proposal.any():
            return proposal
        return confirm(proposal, confident(self.turned, image))


@dataclass
class DimInspector:
    prior: DensityInspector
    dim: ConfirmedDim | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = DensityInspector.learn(train, val, seed)
        return cls(
            prior,
            ConfirmedDim.learn(train, val, seed) if prior.route == "mobile" else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.dim is None:
            return prior
        return resolve(prior, self.dim.predict(image))


def run(root, cache, seed):
    model = ConfirmedDim.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        int(seed),
    )
    records = read(Path("normal_parts_trim_live.json.xz"))
    proposals = {}
    results = {}
    for s, record in records.items():
        rows = results[s] = {}
        for key, image, prior, truth in verified_masks(root, cache, s, record):
            if key not in proposals:
                proposals[key] = model.predict(image)
            candidate = proposals[key]
            if candidate.any():
                rows[key] = {
                    "candidate": score(candidate, truth),
                    "shared": score(candidate & prior, truth),
                    "resolved": score(resolve(prior, candidate), truth),
                }
    return {
        "limits": model.original.limits,
        "turned": model.turned.limits,
        "runs": results,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    result = run(Path(sys.argv[2]), Path(sys.argv[4]), sys.argv[1])
    with lzma.open(Path(sys.argv[3]) / f"{sys.argv[1]}.json.xz", "xt") as stream:
        json.dump(result, stream, allow_nan=False)
