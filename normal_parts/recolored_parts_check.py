"""Refit normal repeated inventories and record full-split surplus decisions."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .mass_count import MassCount
from .recolored_parts import VisibleSurplus


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
    counts = MassCount.learn(
        train, val, rows, float(getattr(detector, "radius", 3)), seed
    )
    model = VisibleSurplus.learn(counts, train, val, seed)
    data = {"limits": model.limits, "images": {}}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            event = model.observe(im)
            prior = counts.predict(im)
            selected = model.predict(im, prior)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )

            def stats(mask, truth=truth):
                return [int((mask & truth).sum()), int(mask.sum())]

            evidence = None
            if event is not None:
                a, b, masks = event
                if not np.array_equal(masks["original"], prior):
                    raise ValueError("Count alarm changed")
                evidence = [a, b, {k: stats(m) for k, m in masks.items()}]
            data["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                stats(prior),
                stats(selected),
                evidence,
            ]
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = run(args.root, args.seed)
    with lzma.open(args.out / f"{args.seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
