"""Measure standalone color mixture proposals, including warnings the pipeline skips."""

import argparse
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from . import site_material_mixture as mixture
from .data import load_normals, read


def check(root, *, rotate=False, uniform=False):
    paths = sorted(root.glob("test/*/*.png"))
    images = [
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        np.stack([read(p) for p in paths]),
    ]
    shape = images[2].shape[1:3]
    if rotate:
        images = [np.ascontiguousarray(np.rot90(x, -1, axes=(1, 2))) for x in images]
    proposals = mixture.review(images, weighted=not uniform)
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
    args = parser.parse_args()
    check(args.root, rotate=args.rotate, uniform=args.uniform)
