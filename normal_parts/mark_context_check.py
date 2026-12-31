"""Refit the surrounding-material check and measure its isolated warnings."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .live_inventory_check import measure
from .mark_contrast import proposals
from .mark_frame import rotate
from .mark_prediction import RepeatedError


class Isolated:
    def __init__(self, detector, allow_partial=False):
        self.detector = detector
        self.allow_partial = allow_partial

    def predict(self, image):
        detector = self.detector
        aligned, turns = detector.align(image)
        hits = proposals(aligned, detector.region)
        mask = detector.context.mask(
            aligned, hits, detector.region[0], allow_partial=self.allow_partial
        )
        return rotate(mask, -turns)


def audit(root, seed, *, single=False, allow_partial=False):
    detector = RepeatedError.fit(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        context=True,
        vote=not single,
    )
    if detector is None or detector.context is None:
        return None
    counts = measure(root, Isolated(detector, allow_partial))
    return {
        "limit": detector.context.limit
        if single
        else [m.limit if m else None for m in detector.context.members],
        "photos": len(counts),
        "proposals": {k: v for k, v in counts.items() if v[2]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        print(
            json.dumps(
                [
                    root.name,
                    audit(
                        root,
                        args.seed,
                        single=args.single,
                        allow_partial=args.allow_partial,
                    ),
                ],
                allow_nan=False,
            ),
            flush=True,
        )
