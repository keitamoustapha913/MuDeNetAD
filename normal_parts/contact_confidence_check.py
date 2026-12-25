"""Refit normal contact readouts and record their scores on each candidate."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .inner_contact import InnerContact
from .inner_contact_check import prepare
from .inner_contact_stability import ADDITIONAL, DEVELOPMENT
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

FRESH = (211, 212, 213)


def run(root, seed, cache=None):
    train, val, rows, gap, positions = prepare(root, seed, cache)
    models = {
        s: InnerContact.learn(gap, train, val, rows, s)
        for s in (seed, *DEVELOPMENT, *ADDITIONAL, *FRESH)
    }
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            im = read(path)
            row = positions(group, i, im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            candidates = {}
            for s, model in models.items():
                scores, masks, values = model.assess(im, row)
                if "expected_track" in masks:
                    candidates[s] = [
                        scores,
                        values[:, 1].tolist(),
                        count(masks["expected_track"], truth)[1:],
                    ]
            images[group + "/" + path.stem] = [int(truth.sum()), candidates]
    return {
        "models": {
            s: [
                m.validation,
                *[[c.weights.tolist(), c.cutoff] for c in (m.confidence, m.peak_only)],
            ]
            for s, m in models.items()
        },
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
