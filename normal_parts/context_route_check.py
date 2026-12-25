"""Compare normal validation decisions with and without matching image context."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .context_route import ContextRoute
from .data import load_normals, read


def run(root, seed, cache=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)
        if detector is None:
            return None

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = {"radius": cache["radius"], "train": cache["train"], "val": cache["cal"]}
    model, result = ContextRoute.learn(train, val, rows, seed)
    if model is None:
        return result
    images = {}
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            row = (
                locate(im)
                if cache is None
                else cache["good" if group == "good" else "logical"][int(path.stem)]
            )
            masks = model.scan.masks(im, row)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            keys = ("prior", "local", "combined", "confirmed", "path")
            images[group + "/" + path.stem] = [
                int(truth.sum()),
                int(truth.size),
                {
                    k: [int((masks[k] & truth).sum()), int(masks[k].sum())]
                    for k in keys
                    if masks[k].any()
                },
            ]
    return result | {"images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    cache = np.load(args.cache) if args.cache else None
    print(
        json.dumps(
            {args.root.name: run(args.root, args.seed, cache)},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
