"""Evaluate local counts when the previous three routes abstain."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .mass_count import MassCount


def eligible(root, seed, product):
    for name in ("context_route", "adaptive_origin", "dual_inventory"):
        rec = json.loads((root / f"normal_parts_{name}_results.json").read_text())[
            str(seed)
        ][product]
        if rec and "images" in rec:
            return False
    return True


def run(root, seed):
    if not eligible(Path("."), seed, root.name):
        return None
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
    model = MassCount.learn(
        train, val, rows, float(getattr(detector, "radius", 3)), seed
    )
    if model is None:
        return {"abstain": True}
    result = {"limits": model.limits, "errors": model.errors, "images": {}}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            masks = model.proposals(im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            result["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {k: [int((m & truth).sum()), int(m.sum())] for k, m in masks.items()},
            ]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {r.name: run(r, args.seed) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
