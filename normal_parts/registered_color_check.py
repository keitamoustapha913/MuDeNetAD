"""Relearn paired views and compare color alarms on previously silent images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .discovery import appearance_modes
from .endpoint_surface import EndpointSurface
from .landmark_inventory import LandmarkInventory
from .registered_color import RegisteredColor


def measure(root, counts, model, **options):
    changed = {}
    for key, (_, predicted, truth) in counts.items():
        if predicted:
            continue
        path = root / "test" / (key + ".png")
        mask = model.predict(read(path), **options)
        if mask is None:
            continue
        hits = 0
        if truth:
            gt = load_mask(root, path.parent.name, path, mask.shape)
            if int(gt.sum()) != truth:
                raise ValueError(f"Annotation changed for {key}")
            hits = int((gt & mask).sum())
        changed[key] = [hits, int(mask.sum()), truth]
    return changed


def compare(root, counts, surface, train, validation, seed):
    results = {}
    for name, options in (
        ("aligned", {}),
        ("constant", {"constant": True}),
        ("initial", {"align": False}),
    ):
        model = RegisteredColor.learn(surface, train, validation, seed, **options)
        if model is None:
            raise ValueError("No recurring components for this control")
        results[name] = measure(root, counts, model)
        if name == "aligned":
            results["limits"] = model.report()
            results["separate"] = measure(root, counts, model, pooled=False)
            results["without_folds"] = measure(root, counts, model, cross_fit=False)
    return results


def check(root, counts, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation, fixed=True)
    surface = EndpointSurface.learn(
        train, validation, appearance_modes(train, seed), inventory, seed
    )
    return compare(root, counts, surface, train, validation, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    runs = json.loads(args.baseline.read_text())["runs"][args.root.name]
    print(
        json.dumps(
            {str(s): check(args.root, runs[str(s)]["counts"], s) for s in args.seeds},
            allow_nan=False,
        )
    )
