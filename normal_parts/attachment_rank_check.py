"""Refit landmarks, alignment, endpoints and tip confirmation using intact pairs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .attachment_rank import AttachmentRank, crops, examples, proposals
from .axis_balance import AxisBalance
from .data import load_normals, read
from .logical_scan_check import count
from .paired_extent import lengths
from .role_vacancy_check import GROUPS


def shorten(views, ends, target):
    """Delete an interior interval and keep the original tip and surroundings."""
    remove = ends - target
    if np.any(remove < 0) or target < 16:
        raise ValueError("Invalid shortened span")
    x = np.arange(views.shape[-1])[None, :]
    index = np.where(x < 16, x, x + remove[:, None]).clip(0, views.shape[-1] - 1)
    return np.take_along_axis(views, index[:, None], axis=2)


@torch.no_grad()
def probe(model, val, rows):
    axis = model.axis
    _, _, views, ends, reverse = examples(axis, val, rows)
    if not len(ends):
        return None

    def measure(x, target=None):
        observed = lengths(axis.endpoint, x.reshape(-1, 2, *x.shape[-2:])).reshape(-1)
        subset = (
            np.ones(len(x), bool)
            if target is None
            else abs(observed - target) <= axis.tolerance
        )
        z = crops(x, observed)[:, None]
        return {
            "measured": int(subset.sum()),
            "half": int((subset & (observed >= axis.expected.min() / 2)).sum()),
            "tip": int((subset & (model.tips(z).flatten().numpy() > 0)).sum()),
            "contrast": int((subset & (model.contrast(z).flatten().numpy() > 0)).sum()),
        }

    result = {
        "intact": measure(views, ends),
        "reverse": measure(reverse.reshape(views.shape)),
    }
    for ratio in (0.45, 0.7):
        target = round(axis.expected.min() * ratio)
        if target >= 16 and target <= ends.min():
            result[str(ratio)] = measure(shorten(views, ends, target), target)
    return result


def run(root, seed, cache=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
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
        rows = cache
    axis = AxisBalance.learn(train, val, rows, seed)
    if axis is None:
        return None
    model = AttachmentRank.learn(axis, train, val, rows, seed)
    if model is None:
        return None
    results = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            scores, tip, check, obs, masks = proposals(
                model, im, locate(im) if cache is None else cache[group][int(path.stem)]
            )
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            results[group + "/" + path.stem] = [
                scores,
                tip,
                check,
                obs,
                {k: count(m, truth) for k, m in masks.items() if m.any()},
            ]
    return {
        "pairs": model.pairs,
        "probe": probe(model, val, rows["val"]),
        "floor": model.floor,
        "expected": axis.expected.tolist(),
        "tolerance": axis.tolerance,
        "images": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), separators=(",", ":"), allow_nan=False))
