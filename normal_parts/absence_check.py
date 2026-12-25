"""Compare vacancy decisions with a shared or leave-one-product-out classifier."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .absence import Absence, count_recovers, profile
from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .vacancy import Vacancy


def collect(root, seed, *, measure=None, measure_normal=None, recovered=None):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    if detector is None:
        return None

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = np.stack([locate(im) for im in train])
    check = np.stack([locate(im) for im in validation])
    model = Vacancy.learn(
        train, validation, rows, check, getattr(detector, "radius", 3), seed
    )
    if model is None:
        return None

    def profiles(images, points, split):
        result = []
        for image, row in zip(images, points, strict=True):
            center, mask, samples = model.samples(image, row)
            result.append(profile(samples))
            if measure_normal is not None:
                measure_normal(split, model, image, center, mask)
        return np.stack(result)

    training = profiles(train, rows, "train")
    calibration = profiles(validation, check, "validation")
    candidates = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        candidates[group] = {}
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            row = locate(image)
            if (row[:, 2] >= model.threshold).sum() == detector.count - 1:
                center, mask, samples = model.samples(image, row)
                candidates[group][path.stem] = profile(samples)
                if recovered is not None and count_recovers(
                    detector, image, model.threshold
                ):
                    recovered.append(group + "/" + path.stem)
                if measure is not None:
                    measure(path, model, image, center, mask)
    return training, calibration, candidates


def compare(products, seed):
    usable = {k: v[0] for k, v in products.items() if v is not None}
    if len(usable) < 2:
        raise ValueError("Need at least two products with predictable positions")
    shared = Absence.fit(usable.values(), seed)
    result = {}
    for name, item in products.items():
        if item is None:
            result[name] = {"usable": False}
            continue
        training, calibration, groups = item
        other = Absence.fit([x for k, x in usable.items() if k != name], seed)
        result[name] = report = {
            "usable": True,
            "training": len(training),
            "validation": len(calibration),
        }
        typical = np.median(calibration[:, 6])
        for group, rows in groups.items():
            report[group] = {}
            if not rows:
                continue
            samples = np.stack(list(rows.values()))
            baseline = samples[:, 6] < calibration[:, 6].min()
            pooled = shared.score(samples, calibration) > 0
            transfer = other.score(samples, calibration) > 0
            methods = {
                "baseline": baseline,
                "half_odds": samples[:, 6] < typical / (2 - typical),
                "shared": pooled,
                "held_out": transfer,
                "shared_veto": baseline & pooled,
                "held_out_veto": baseline & transfer,
            }
            report[group] = {
                k: [key for key, keep in zip(rows, mask, strict=True) if keep]
                for k, mask in methods.items()
            }
            report[group]["candidates"] = list(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Product folders need distinct names")
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    data = {root.name: collect(root, args.seed) for root in args.roots}
    print(json.dumps(compare(data, args.seed)))
