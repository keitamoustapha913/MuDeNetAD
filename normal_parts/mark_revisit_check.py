"""Measure recovery of individual strokes after a group alarm."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .material_marks import Marks, distinct_masks, scan


def edits(images, area, seed, number):
    """Keep separate masks, including when two shapes touch."""
    centers = np.argwhere(
        cv.erode(
            area.astype("B"),
            np.ones((81, 81), "B"),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    )
    if not len(centers):
        return
    rng = np.random.default_rng(seed)
    for image in images:
        center = centers[rng.integers(len(centers))][::-1]
        strokes = np.zeros((number, *area.shape), "B")
        for i, stroke in enumerate(strokes):
            angle = rng.uniform(0, 2 * np.pi)
            offset = rng.uniform(15, 28) * np.array([np.cos(angle), np.sin(angle)])
            point = center if i == 0 else center + offset
            angle = rng.uniform(0, np.pi)
            delta = rng.uniform(5, 10) * np.array([np.cos(angle), np.sin(angle)])
            cv.line(
                stroke,
                tuple(np.rint(point - delta).astype(int)),
                tuple(np.rint(point + delta).astype(int)),
                1,
                int(rng.integers(3, 6)),
            )
        truth = strokes.max(0)
        alpha = cv.GaussianBlur(truth.astype("f"), (7, 7), rng.uniform(0.8, 1.5))[
            ..., None
        ]
        edited = np.rint((1 - alpha) * image + alpha * rng.uniform(45, 100)).astype("B")
        yield edited, strokes


def score(mask, strokes):
    if mask is None:
        return [0, 0, 0, 0]
    truth = strokes.any(0)
    hits = (mask & strokes).sum((1, 2))
    return [
        1,
        int(np.all(hits > 0)),
        int(np.all(2 * hits >= strokes.sum((1, 2)))),
        float(200 * (truth & mask).sum() / (truth.sum() + mask.sum())),
    ]


def split_views(model, image, before):
    """Separate the specialist's distinct detections from the remaining views."""
    if before is None:
        return [None, None]
    hits = scan(image, model.area, model.hi, model.lo, candidates=model.candidates)
    kept = []
    distinct_masks(
        hits, model.fallback[0], model.area, model.hi, model.lo, accepted_hits=kept
    )
    # Use identity because a hit contains an array and the original tuple is retained.
    other = [hit for hit in hits if all(hit is not selected for selected in kept)]
    return [model.revisit_candidates(group, before) for group in (kept, other)]


def measure(model, images, number, *, split=False):
    original = replace(model, revisit=False)
    results = []
    for im, strokes in edits(images, model.area, 6231, number):
        before, after = original.propose(im), model.propose(im)
        if (before is None) != (after is None) or (
            before is not None and (before & ~after).any()
        ):
            raise ValueError(
                "Revisit must preserve each warning and every predicted pixel"
            )
        extra = split_views(model, im, before) if split else []
        results.append([score(mask, strokes) for mask in (before, *extra, after)])
    if not results:
        return None
    return [
        [len(results), *row[:3].astype(int).tolist(), float(row[3] / len(results))]
        for row in np.sum(results, axis=0)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--split",
        action="store_true",
        help="Include distinct-only and remaining-only rescoring between the two baselines",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train, valid, healthy = [
        load_normals(args.root / split / "good")
        for split in ("train", "validation", "test")
    ]
    for seed in (42, 7):
        model = Marks.fit(train, valid, seed, refine=True, revisit=True)
        if model is not None:
            print(
                json.dumps(
                    {
                        seed: {
                            n: measure(model, healthy, n, split=args.split)
                            for n in (1, 2, 3)
                        }
                    },
                    allow_nan=False,
                )
            )
