"""Compare region selection policies on new color edits and unedited normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals, pose, translate
from .landmark_inventory import LandmarkInventory
from .landmark_motion import learn_variant_detector
from .region_evidence import RegionEvidence, observations, parts, scores


def checks(model, detector, validation, good):
    valid = detector.valid
    clean = [
        f for _, items in observations(model, validation, valid) for _, _, f in items
    ]
    size_limit = max(f[0] for f in clean)
    names = ("seed_count", "learned", "area", "all")
    negative = np.zeros(len(names), int)
    hits = np.zeros(len(names), int)
    dice = np.zeros(len(names))
    distance = cv.distanceTransform(np.uint8(valid), cv.DIST_L2, 5)
    y, x = np.where(distance >= 18)
    if not len(y):
        raise ValueError("No eligible interior for the edit")
    rng = np.random.default_rng(128)
    for altered, images in ((False, good), (True, validation)):
        for image in images:
            im = translate(image, pose(image, model.template))
            mode = model.global_code(im).argmax()
            center, scale = model.avg[mode], model.scale[mode]
            target = np.zeros(valid.shape, np.uint8)
            if altered:
                i = rng.integers(len(x))
                cv.circle(target, (int(x[i]), int(y[i])), 18, 1, -1)
                shift = rng.standard_normal(3)
                shift -= shift.mean()
                shift = shift * 36 / np.linalg.norm(shift)
                im = np.uint8(np.clip(im + target[:, :, None] * shift, 0, 255))
            base = model.pixel.score(im, center, scale)
            raw = cv.blur((np.abs(im - center) / (scale + 5)).mean(2), (7, 7))
            confident = (base > 0.9) & (raw > 3.5) & (model.calibration < 0.75)
            items = list(parts(base, valid, im - center, scale))
            if not items:
                continue
            values = scores(detector.net, [f for _, _, f in items])
            masks = np.zeros((len(names), *target.shape), bool)
            for score, (window, region, f) in zip(values, items, strict=True):
                count = confident[window][region].sum()
                policies = (
                    count > max(40, region.sum() * 0.03),
                    score > detector.limit,
                    f[0] > size_limit,
                    True,
                )
                for j, accept in enumerate(policies):
                    if accept:
                        masks[j][window] |= region
            if altered:
                overlap = (masks & target).sum((1, 2))
                hits += overlap > 0
                dice += 2 * overlap / (masks.sum((1, 2)) + target.sum())
            else:
                negative += masks.any((1, 2))
    return {
        "edited": len(validation),
        "good": len(good),
        "area_limit": round(np.expm1(size_limit * 6)),
        "methods": {
            name: {
                "hits": int(hits[j]),
                "mean_dice": float(dice[j] / len(validation)),
                "false_alarms": int(negative[j]),
            }
            for j, name in enumerate(names)
        },
    }


def run(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation, fixed=True)
    model = learn_variant_detector(inventory, train, seed)
    if model is None:
        raise ValueError("No moving appearance regions")
    model.calibrate(validation)
    detector = RegionEvidence.learn(model, train, validation, seed)
    if detector is None:
        raise ValueError("No eligible region classifier")
    return checks(model, detector, validation, load_normals(root / "test/good"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed), indent=2))
