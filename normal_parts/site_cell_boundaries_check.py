"""Refit the standalone boundary model after a quarter turn."""

import argparse
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from . import site_cell_boundaries as boundaries
from . import site_set_completion as sets
from .data import load_normals, read


def check(root, rotate=False):
    paths = sorted(root.glob("test/*/*.png"))
    images = [
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        np.stack([read(p) for p in paths]),
    ]
    shape = images[2].shape[1:3]
    if rotate:
        images = [np.rot90(batch, -1, axes=(1, 2)) for batch in images]
    group = sets.discover(images[0])
    if group is None:
        raise ValueError("No recurring group")
    changes = boundaries.review(images, group)
    for j, seed in enumerate((42, 7)):
        hits = []
        for (i, column), mask in sorted(changes.items()):
            if column != j:
                continue
            path = paths[i]
            if rotate:
                mask = np.rot90(mask)
            label = path.parent.name
            dice = 0.0
            if label != "good":
                truth = load_mask(root, label, path, shape)
                dice = 200 * (mask & truth).sum() / max(1, mask.sum() + truth.sum())
            print(seed, label, path.stem, round(dice, 3))
            if dice > 0:
                hits.append(dice)
        print(
            seed,
            "photos with overlap",
            len(hits),
            "mean Dice on hits",
            round(float(np.mean(hits)), 3) if hits else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()
    check(args.root, args.rotate)
