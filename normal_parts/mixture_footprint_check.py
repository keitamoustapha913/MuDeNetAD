"""Audit whole-material proposals without using defect masks to fit or predict."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .mixture_footprint import MixtureFootprints
from .role_vacancy_check import GROUPS


def audit(
    root,
    train,
    valid,
    seed,
    *,
    rotate=False,
    shared_coverage=True,
    interior_confidence=True,
):
    detector = MixtureFootprints.fit(
        train,
        valid,
        seed,
        shared_coverage=shared_coverage,
        interior_confidence=interior_confidence,
    )
    if detector is None:
        return None
    records = []
    for model in detector.models:
        candidates = {}
        for group in GROUPS:
            for path in sorted((root / "test" / group).glob("*.png")):
                im = read(path)
                if rotate:
                    im = cv.rotate(im, cv.ROTATE_90_COUNTERCLOCKWISE)
                mask = detector.predict(im, model.part)
                if np.array_equal(mask, model.part):
                    continue
                prior = model.part
                if rotate:
                    prior, mask = np.rot90(prior, -1), np.rot90(mask, -1)
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else load_mask(root, group, path, mask.shape)
                )
                candidates[group + "/" + path.stem] = [
                    count(m, truth) for m in (prior, mask)
                ]
        records.append(
            {
                "floor": model.floor,
                "cutoff": model.cutoff,
                "shared_floor": model.shared[1] if model.shared else None,
                "area": int(model.part.sum()),
                "candidates": candidates,
            }
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Refit on rotated photos and reverse rotation for scoring",
    )
    parser.add_argument("--without-interior-confidence", action="store_true")
    parser.add_argument("--without-shared-coverage", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        train, valid = [
            load_normals(root / split / "good") for split in ("train", "validation")
        ]
        if args.rotate:
            train, valid = [
                np.ascontiguousarray(np.rot90(batch, axes=(1, 2)))
                for batch in (train, valid)
            ]
        for seed in (42, 7):
            print(
                json.dumps(
                    [
                        root.name,
                        seed,
                        audit(
                            root,
                            train,
                            valid,
                            seed,
                            rotate=args.rotate,
                            shared_coverage=not args.without_shared_coverage,
                            interior_confidence=not args.without_interior_confidence,
                        ),
                    ],
                    allow_nan=False,
                ),
                flush=True,
            )
