"""Compare simulated shading against donor patches with equal training budgets."""

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import torch

from .shared_contact_path import Inspector
from .shared_contact_path_report import evaluate
from .shared_experts import groups
from .shared_relief import learn
from .shared_surface_swap import Swap, response


@dataclass
class Comparison:
    relief: Swap
    patch: Swap

    @classmethod
    def fit(cls, images, valid, seed):
        relief = learn(images, valid, seed)
        if relief is None:
            return None
        return cls(relief, Swap.learn(images, valid, seed, steps=650))

    def options(self, image, prior):
        result = self.relief.options(image, prior)
        return {
            "prior": prior,
            "patch": self.patch.options(image, prior)["relative"],
            "raw": result["raw"],
            "wide": result["wide"],
            "joint": result["relative"],
        }


def ceiling(truth, records):
    """Allow every positive region through, irrespective of the alarm threshold."""
    covered = False
    for (x, y, w, _), z in records:
        local = truth[y : y + w, x : x + w]
        if not local.any():
            continue
        covered = True
        positive = (cv.blur(z, (3, 3)) > 0).astype("f")
        if (local & (cv.resize(positive, (w, w)) > 0.5)).any():
            return "reachable"
    return "no_positive_overlap" if covered else "outside"


def run(roots, seed, cache=None):
    counts = Counter()

    def audit(checks, image, label, truth, outputs):
        if label != "structural_anomalies" or (truth & outputs["joint"]).any():
            return
        if outputs["prior"].any():
            counts["prior_warning"] += 1
            return
        surface = checks.relief
        records = (
            pair
            for role, crops in groups(image, surface.parts)
            if role in surface.references
            for pair in zip(crops, response(surface.net, crops), strict=True)
        )
        counts[ceiling(truth, records)] += 1

    evaluate(
        roots,
        seed,
        cache,
        "shared_contact_path",
        Inspector,
        Comparison.fit,
        audit=audit,
    )
    print(seed, "structural misses", dict(sorted(counts.items())), file=sys.stderr)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
