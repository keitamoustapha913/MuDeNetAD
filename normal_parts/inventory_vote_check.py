"""Refit normal texture counts on a common support and audit candidate shortages."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .free_space import FreeSpace
from .inventory_vote import InventoryVote
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def run(root, seed, reference, cache=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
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
        rows = cache
    vote = InventoryVote.learn(train, val, rows, seed)
    if vote is None:
        return None
    region = vote.models[0].region
    radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
    space = FreeSpace.learn(train, SimpleNamespace(region=region, radius=radius), seed)
    if space is None:
        return None
    floor = float(rows["val"][:, -2, 2].min())
    if floor != reference["limits"][0]:
        raise ValueError("Changed landmark calibration")
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            key = group + "/" + path.stem
            im = read(path)
            row = locate(im) if cache is None else cache[group][i]
            weak = bool(row[-2, 2] < floor)
            if not weak and reference["images"][key][1] is None:
                images[key] = None
                continue
            counts = [m.measure(im, row[0]) for m in vote.models]
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[key] = [weak, counts, count(space.predict(im), truth)]
    return {
        "areas": vote.areas,
        "region": int(region.sum()),
        "fit": [[m.index, m.radius, m.minimum, m.outside] for m in vote.models],
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    reference = (
        json.loads(args.reference.read_text())
        if args.reference
        else json.loads(
            Path("normal_parts_residual_inventory_results.json").read_text()
        )[str(args.seed)]
    )
    print(
        json.dumps(
            run(args.root, args.seed, reference), allow_nan=False, separators=(",", ":")
        )
    )
