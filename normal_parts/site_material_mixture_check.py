"""Measure standalone color mixture proposals, including warnings the pipeline skips."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from . import site_material_mixture as mixture
from .data import load_normals, read


def check(
    root,
    *,
    rotate=False,
    uniform=False,
    aligned=False,
    verify_turn=False,
    core_only=False,
):
    paths = sorted(root.glob("test/*/*.png"))
    images = [
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        np.stack([read(p) for p in paths]),
    ]
    shape = images[2].shape[1:3]
    if rotate:
        images = [np.ascontiguousarray(np.rot90(x, -1, axes=(1, 2))) for x in images]
    review = (
        partial(mixture.aligned_review, confirm=not core_only)
        if aligned
        else mixture.review
    )
    proposals = review(images, weighted=not uniform)
    if verify_turn:
        turned = [np.rot90(x, -1, axes=(1, 2)) for x in images]
        repeated = review(turned, weighted=not uniform)
        missing = proposals.keys() ^ repeated.keys()
        changed = [
            key
            for key in proposals.keys() & repeated.keys()
            if not np.array_equal(proposals[key], np.rot90(repeated[key]))
        ]
        print("Changed decisions", len(missing), "changed outlines", len(changed))
        if missing or changed:
            raise ValueError("Quarter turn changed the standalone predictions")
        print("Identical proposals", len(proposals))
    for (i, column), mask in sorted(proposals.items()):
        path = paths[i]
        if rotate:
            mask = np.rot90(mask)
        label = path.parent.name
        predicted = int(mask.sum())
        target = overlap = 0
        if label != "good":
            truth = load_mask(root, label, path, shape)
            target = int(truth.sum())
            overlap = int((mask & truth).sum())
        print(
            (42, 7)[column],
            label,
            path.stem,
            predicted,
            target,
            overlap,
            round(200 * overlap / max(predicted + target, 1), 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Refit on clockwise quarter turns and reverse the predicted masks",
    )
    parser.add_argument(
        "--uniform",
        action="store_true",
        help="Give every sample inside the fixed region equal weight",
    )
    parser.add_argument(
        "--aligned",
        action="store_true",
        help="Choose a sampling frame from healthy training photos",
    )
    parser.add_argument(
        "--verify-turn",
        action="store_true",
        help="Repeat training on a quarter turn and compare every predicted pixel",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Disable neighborhood confirmation for the aligned diagnostic",
    )
    args = parser.parse_args()
    if args.core_only and not args.aligned:
        parser.error("--core-only requires --aligned")
    check(**vars(args))
