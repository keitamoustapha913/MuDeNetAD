"""Measure the best possible gain from fixing only complete structural misses."""

import sys
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .data import read
from .shared_palette_refine_report import load_prior, unpack


def audit(rows):
    overlap = total = missed = removed = 0
    partial = []
    for path, mask, truth in rows:
        hit = int((mask & truth).sum())
        size = int(mask.sum() + truth.sum())
        overlap += hit
        total += size
        if truth.any() and not hit:
            missed += int(truth.sum())
            removed += int(mask.sum())
        elif hit:
            partial.append((size - 2 * hit, path))
    ceiling = 200 * (overlap + missed) / max(1, total + missed - removed)
    yield f"overlap {overlap} total {total} missed {missed} removed {removed} ceiling {ceiling:.3f}"
    for error, path in sorted(partial, reverse=True)[:5]:
        yield f"partial {path} incorrect_pixels {error}"


def rows(root, seed, archive):
    for path in sorted(root.glob("test/*/*.png")):
        label = path.parent.name
        if label not in ("good", "structural_anomalies"):
            continue
        shape = read(path).shape[:2]
        mask = unpack(
            archive[root.name, seed, path.relative_to(root).as_posix()], shape
        )
        truth = (
            np.zeros_like(mask)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        yield path.name, mask, truth


if __name__ == "__main__":
    root = Path(sys.argv[1])
    args = sys.argv[2:]
    for seed, source in zip(args[::2], args[1::2], strict=True):
        for line in audit(rows(root, int(seed), load_prior(source))):
            print(root.name, seed, line)
