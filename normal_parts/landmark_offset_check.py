"""Measure correction of synthetic shifts and compare strip proposals after refinement."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .band_confidence import BandConfidence
from .band_confidence_check import FRESH
from .data import load_normals, read
from .film_context import examples, observe, overlaps
from .landmark_band import ComponentPositions
from .landmark_offset import LandmarkOffset
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def errors(components, offset, val):
    rng = np.random.default_rng(550)
    pairs = []
    for im in val:
        rows = components.locate(im)
        if rows is None:
            continue
        shifted = rows.copy()
        shifted[:, :2] += rng.normal(0, components.radius * 3 / 16, (len(rows), 2))
        refined = offset.refine(im, shifted)
        pairs.extend(
            np.column_stack(
                [
                    np.linalg.norm(r[:, :2] - rows[:, :2], axis=1)
                    for r in (shifted, refined)
                ]
            )
        )
    return np.mean(pairs, 0).tolist()


def run(root, seed):
    train, val = [
        load_normals(root / group / "good") for group in ("train", "validation")
    ]
    detector = learn_landmarks(train, seed, refine=True)
    components = ComponentPositions(
        detector, float(detector.radius) * max(train.shape[1:3]) / 96
    )
    offset = LandmarkOffset.learn(components, train, seed)
    samples = examples(components, train, val, seed)
    fits = {s: BandConfidence.fit(samples, s) for s in (seed, *FRESH)}
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows = components.locate(im)
            refined = offset.refine(im, rows)
            rotated = None
            if rows is not None:
                rotated = rows.copy()
                delta = refined[:, :2] - rows[:, :2]
                rotated[:, :2] += np.column_stack([-delta[:, 1], delta[:, 0]])
            decisions = {}
            coverage = []
            for mode, points in [
                ("original", rows),
                ("refined", refined),
                ("rotated", rotated),
            ]:
                sample = observe(im, points)
                coverage.append(
                    float(overlaps(sample[1], truth).max())
                    if sample is not None and truth.any()
                    else 0
                )
                for s, fit in fits.items():
                    masks, _ = fit.candidates(truth.shape, sample)
                    if "fixed" in masks:
                        decisions.setdefault(s, {})[mode] = count(
                            masks["fixed"], truth
                        )[1:]
            images[group + "/" + path.stem] = [int(truth.sum()), coverage, decisions]
    return {"errors": errors(components, offset, val), "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
