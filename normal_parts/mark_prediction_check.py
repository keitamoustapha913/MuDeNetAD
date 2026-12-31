"""Audit conditional predictions before applying the empty-mask guard."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .live_inventory_check import measure
from .mark_prediction import RepeatedError
from .mark_variation_check import cases, record, summarize, views


class Rotated:
    def __init__(self, model):
        self.model = model

    def predict(self, image):
        return np.rot90(
            self.model.predict(cv.rotate(image, cv.ROTATE_90_COUNTERCLOCKWISE)), -1
        )


def score_control(predictor, bank):
    """Compare single-peak ranking with and without predicted variance."""
    rows = {"error": {}, "scaled": {}}
    for group, name, labels, patches in bank:
        scores = predictor.score(patches) if patches else {}
        for method, groups in rows.items():
            groups.setdefault(group, {})[name] = record(scores.get(method, []), labels)
    return {method: summarize(groups) for method, groups in rows.items()}


def audit(root, seed, *, rotate=False, control=False):
    def photos(split):
        images = load_normals(root / split / "good")
        return np.ascontiguousarray(np.rot90(images, axes=(1, 2))) if rotate else images

    model = RepeatedError.fit(photos("train"), photos("validation"), seed)
    if model is None:
        return None
    if control:
        samples = cases(root, model.region[0])
        bank = views(
            model.region,
            (row for row in samples if row[0] in ("validation", "healthy", "real")),
        )
        return score_control(model.predictor, bank)
    counts = measure(root, Rotated(model) if rotate else model)
    return {
        "limit": model.limit,
        "support": model.support,
        "photos": len(counts),
        "proposals": {k: v for k, v in counts.items() if v[2]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rotate", action="store_true")
    mode.add_argument("--control", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        for seed in (42, 7):
            print(
                json.dumps(
                    [
                        root.name,
                        seed,
                        audit(root, seed, rotate=args.rotate, control=args.control),
                    ],
                    allow_nan=False,
                ),
                flush=True,
            )
