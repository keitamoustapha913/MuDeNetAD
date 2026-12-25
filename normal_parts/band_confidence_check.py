"""Refit band scoring on normal data and compare rules on shared proposals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .band_confidence import BandConfidence
from .data import load_normals, read
from .film_context import examples, observe
from .film_stress import variants
from .landmark_band import ComponentPositions
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

FRESH = (211, 212, 213)


def run(root, seed):
    train, val = [
        load_normals(root / group / "good") for group in ("train", "validation")
    ]
    detector = learn_landmarks(train, seed, refine=True)
    radius = float(detector.radius) * max(train.shape[1:3]) / 96
    components = ComponentPositions(detector, radius)
    samples = examples(components, train, val, seed)
    if samples is None:
        raise ValueError("No band examples on learned landmarks")
    fits = {s: BandConfidence.fit(samples, s) for s in (seed, *FRESH)}

    def evaluate(im, truth):
        sample = observe(im, components.locate(im))
        decisions = {}
        for s, fit in fits.items():
            masks, _ = fit.candidates(im.shape[:2], sample)
            if masks:
                decisions[s] = {k: count(m, truth)[1:] for k, m in masks.items()}
        return [int(truth.sum()), decisions]

    images = {}
    synthetic = {}
    rng = np.random.default_rng(548)
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = evaluate(im, truth)
            if group == "good" and (rows := components.locate(im)) is not None:
                row = rows[rng.integers(len(rows))]
                for name, edited, mask in variants(im, row, rng):
                    synthetic.setdefault(name, {})[path.stem] = evaluate(edited, mask)
    return {
        "fits": {
            s: {
                "models": {k: m.report() for k, m in fit.models.items()},
                "equal_limit": fit.equal_limit,
                "weights": fit.readout.weights.tolist(),
                "limit": fit.readout.limit,
            }
            for s, fit in fits.items()
        },
        "images": images,
        "synthetic": synthetic,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
