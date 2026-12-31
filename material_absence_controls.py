"""Measure how much material can remain before an absence warning fires."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from material_absence import (
    chroma,
    review_options,
    review_type,
    thumbnail,
)
from normal_parts.data import load_normals

FRACTIONS = (0, 0.125, 0.25, 0.5, 1)


def controls(model, valid, *, rows=False):
    fields = np.stack([chroma(thumbnail(image)) for image in valid])
    if not model.parts:
        return []
    background = ~np.logical_or.reduce([mask for mask, _ in model.parts])
    rng = np.random.default_rng(2027 if rows else 2026)
    result = []
    for mask, score in model.parts:
        # Draw from a different validation image and preserve contiguous rows or columns
        # of the original material, alternating which side remains visible.
        source = np.roll(fields[:, background], 1, axis=0)
        if not source.shape[1]:
            raise ValueError("No background for controls")
        foreign = np.take_along_axis(
            source, rng.integers(source.shape[1], size=fields[:, mask].shape), axis=1
        )
        order = np.argsort(np.where(mask)[0 if rows else 1], kind="stable")
        rank = np.argsort(order)
        keep = np.where(
            np.arange(len(valid))[:, None] % 2 == 0, rank, len(rank) - 1 - rank
        )
        counts = {}
        for fraction in FRACTIONS:
            samples = fields.copy()
            samples[:, mask] = np.where(
                keep < round(fraction * len(rank)), fields[:, mask], foreign
            )
            counts[str(fraction)] = int((score(samples) > 0).sum())
        result.append({"area": len(rank), "views": len(valid), "alarms": counts})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    review_options(parser)
    parser.add_argument("--rows", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    reviewer = review_type(args)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        for seed in (42, 7):
            model = reviewer.fit(train, valid, seed)
            print(
                root.name,
                seed,
                json.dumps(controls(model, valid, rows=args.rows)),
                flush=True,
            )
        del train, valid
