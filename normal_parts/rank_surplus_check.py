"""Measure ranked surplus masks for products with a learned mobile pair."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .axis_balance import AxisBalance
from .data import load_normals, read
from .rank_surplus import RankSurplus


def run(root, seed, cache=None):
    base = json.loads(Path("normal_parts_dual_inventory_results.json").read_text())[
        str(seed)
    ][root.name]
    if base is None or base["axis"] is None:
        return None
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = {"radius": cache["radius"], "train": cache["train"], "val": cache["cal"]}
    axis = AxisBalance.learn(train, val, rows, seed)
    if axis is None or json.loads(json.dumps(axis.evidence)) != base["axis"]:
        raise ValueError("Different pair fit")
    model = RankSurplus.learn(axis, train, val, rows, seed)
    if model is None:
        return None
    images = {}
    for key, (t, maps) in base["images"].items():
        if "restore" in maps or "short" in maps:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        row = (
            locate(im)
            if cache is None
            else cache["good" if key.startswith("good/") else "logical"][int(path.stem)]
        )
        masks, confidence = model.inspect(im, row)
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if t
            else np.zeros(im.shape[:2], bool)
        )
        if int(truth.sum()) != t:
            raise ValueError(key)
        images[key] = [
            t,
            confidence,
            {
                k: [int((m & truth).sum()), int(m.sum())]
                for k, m in masks.items()
                if m.any()
            },
        ]
    return {"limits": model.limits, "images": images}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    cache = np.load(args.cache) if args.cache else None
    print(
        json.dumps(
            {r.name: run(r, args.seed, cache) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
