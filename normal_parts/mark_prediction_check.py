"""Audit conditional predictions before applying the empty-mask guard."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .live_inventory_check import measure
from .mark_prediction import RepeatedError
from .mark_variation_check import cases, record, summarize, views
from .role_vacancy_check import GROUPS


class Rotated:
    def __init__(self, model, turns=1):
        self.model = model
        self.turns = turns

    def predict(self, image):
        return np.rot90(
            self.model.predict(np.ascontiguousarray(np.rot90(image, self.turns))),
            -self.turns,
        )


def score_control(predictor, bank):
    """Compare single-peak ranking with and without predicted variance."""
    rows = {"error": {}, "scaled": {}}
    for group, name, labels, patches in bank:
        scores = predictor.score(patches) if patches else {}
        for method, groups in rows.items():
            groups.setdefault(group, {})[name] = record(scores.get(method, []), labels)
    return {method: summarize(groups) for method, groups in rows.items()}


def aligned_samples(model, samples):
    for group, name, image, mask in samples:
        if group in ("validation", "healthy", "real"):
            aligned, turns = model.align(image)
            yield group, name, aligned, None if mask is None else np.rot90(mask, turns)


def compare_masks(model, images):
    """Compare full masks after undoing each turn, including healthy photos."""
    changed = [0, 0, 0]
    pixels = [0, 0, 0]
    count = warnings = 0
    for image in images:
        expected = model.predict(image)
        count += 1
        warnings += int(expected.any())
        for k in range(1, 4):
            observed = Rotated(model, k).predict(image)
            delta = int(np.count_nonzero(expected != observed))
            pixels[k - 1] += delta
            changed[k - 1] += int(delta > 0)
    if not count:
        raise ValueError("No photos to compare")
    return {
        "photos": count,
        "warnings": warnings,
        "changed_masks": changed,
        "changed_pixels": pixels,
    }


def audit(
    root,
    seed,
    *,
    rotate=0,
    control=False,
    align=True,
    test_turns=0,
    compare=False,
    footprint="aligned",
):
    def photos(split):
        images = load_normals(root / split / "good")
        return (
            np.ascontiguousarray(np.rot90(images, int(rotate), axes=(1, 2)))
            if rotate
            else images
        )

    model = RepeatedError.fit(photos("train"), photos("validation"), seed, align=align)
    if model is None:
        return None
    model.footprint_mode = footprint
    if compare:
        return {
            g: compare_masks(
                model, (read(p) for p in sorted((root / "test" / g).glob("*.png")))
            )
            for g in GROUPS
        }
    if control:
        area = (
            np.rot90(model.region[0], -model.frame.turns)
            if model.frame
            else model.region[0]
        )
        samples = cases(root, area)
        bank = views(
            model.region,
            aligned_samples(model, samples),
        )
        return score_control(model.predictor, bank)
    turns = int(rotate or test_turns)
    counts = measure(root, Rotated(model, turns) if turns else model)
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
    mode.add_argument("--rotate", action="store_const", const=1, default=0)
    mode.add_argument("--turns", type=int, choices=(1, 2, 3))
    mode.add_argument("--test-turns", type=int, choices=(1, 2, 3), default=0)
    parser.add_argument("--without-alignment", action="store_true")
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--compare-masks", action="store_true")
    parser.add_argument(
        "--footprint", choices=("aligned", "disk", "cross", "all"), default="aligned"
    )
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
                        audit(
                            root,
                            seed,
                            rotate=args.turns or args.rotate,
                            control=args.control,
                            test_turns=args.test_turns,
                            compare=args.compare_masks,
                            footprint=args.footprint,
                            align=not args.without_alignment,
                        ),
                    ],
                    allow_nan=False,
                ),
                flush=True,
            )
