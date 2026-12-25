"""Refit the selected predictor and compare every PNG recount with the archive."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .logical_scan_results import summarize
from .repeat_surface import RepeatSurface
from .role_vacancy_check import GROUPS


def replay(root, seed, archive):
    run = archive[root.name][str(seed)]
    model = RepeatSurface.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if not model.cells or sorted(model.pairs) != [
        tuple(map(tuple, p)) for p in run["pairs"]
    ]:
        raise ValueError("Attachment associations changed")
    results = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            key = group + "/" + path.stem
            image = read(path)
            mask = model.predict(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            results[key] = count(mask, truth)
            if results[key] != run["images"][key]["paired"]:
                raise ValueError(f"Different prediction counts at {key}")
    if results.keys() != run["images"].keys():
        raise ValueError("Different image set")
    return summarize(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--archive", type=Path, default=Path("normal_parts_repeat_surface_results.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(args.seed, replay(args.root, args.seed, json.loads(args.archive.read_text())))
