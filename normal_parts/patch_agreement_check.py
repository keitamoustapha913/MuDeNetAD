"""Evaluate learned patch agreement on previously empty predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .consensus_results import expected
from .data import load_normals, read
from .logical_scan_results import summarize
from .patch_agreement import Boundary, PatchAgreement


def run(root, seed):
    base = expected(Path("."))[0][root.name][str(seed)]
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = PatchAgreement.learn(train, val, seed)
    boundary = Boundary.learn(model, train, seed)
    names = (
        list(model.limits)
        + [
            f"{name}_{mode}"
            for name in ("local", "location", "average", "z1", "z7")
            for mode in ("peak", "positive", "fine", "strong")
        ]
        + ["learned"]
    )
    changes = {k: {} for k in names}
    for key, (t, _, p) in base.items():
        if p:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        masks = model.masks(image, boundary)
        if not any(mask.any() for mask in masks.values()):
            continue
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if path.parent.name != "good"
            else np.zeros(image.shape[:2], bool)
        )
        if t != truth.sum():
            raise ValueError(key)
        for k, m in masks.items():
            if m.any():
                changes[k][key] = [
                    t,
                    int((truth & m).sum()),
                    int(m.sum()),
                ]
    return {
        "limits": model.limits,
        "changes": changes,
        "reports": {
            "prior": summarize(base),
            **{k: summarize(base | v) for k, v in changes.items()},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed), separators=(",", ":"), allow_nan=False))
