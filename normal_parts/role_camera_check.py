"""Re-detect landmarks after translating whole normal photographs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .area_landmarks import learn_landmarks
from .data import load_normals
from .layout_prediction import LayoutPrediction
from .role_completion import RoleCompletion, RolePolicy, patch_radius, patches
from .set_completion import hide_one


def translate(image, delta):
    dx, dy = delta
    return cv.warpAffine(
        image,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        image.shape[1::-1],
        borderMode=cv.BORDER_REPLICATE,
    )


def references(detected, original, shifts):
    """Match only for scoring. Preserve the detector's original output order."""
    return np.stack(
        [
            expected[linear_sum_assignment(cdist(found, expected))[1]]
            for found, expected in zip(
                detected, original + shifts[:, None], strict=True
            )
        ]
    )


def rmse(a, b):
    return float(np.mean(((a - b) ** 2).sum(-1)) ** 0.5)


def check(root, seed, *, fraction=0.10):
    train = load_normals(root / "train/good")
    net = learn_landmarks(train, seed, refine=True)

    def locate(images):
        return np.stack([net.locate(im)[0][: net.count] for im in images])

    points = locate(train)
    size = np.array(train.shape[1:3][::-1])
    radius = patch_radius(points, getattr(net, "radius", 3), max(size))

    def crop(images, rows):
        return np.stack(
            [patches(im, p, radius) for im, p in zip(images, rows, strict=True)]
        )

    model = RoleCompletion.fit(points, crop(train, points), seed)
    prior = LayoutPrediction.fit(points, seed)
    rng = np.random.default_rng(seed)

    def observe(folder):
        clean = load_normals(root / folder / "good")
        shifts = rng.choice([-1, 1], (len(clean), 2)) * np.rint(size * fraction).astype(
            int
        )
        views = [translate(im, d) for im, d in zip(clean, shifts, strict=True)]
        found = locate(views)
        x, _ = hide_one(found)
        prediction = model.predict(x, hide_one(crop(views, found))[0])
        return found, prediction, clean, shifts

    calibration, prediction, _, _ = observe("validation")
    error = rmse(prediction, calibration.reshape(-1, 2))
    policy = RolePolicy.calibrate(prior, model, points, calibration, error)
    detected, visual, good, shifts = observe("test")
    visible, target = hide_one(detected)
    old = policy.predict_coordinates(visible)
    baseline = policy.baseline
    method = baseline["selected"]
    switch = policy.use_visual
    reference = references(detected, locate(good), shifts).reshape(-1, 2)
    return {
        "previous": method,
        "switch": switch,
        "deletions": len(target),
        "shift": abs(shifts[0]).tolist(),
        "outside": int(((reference < 0) | (reference >= size)).any(1).sum()),
        "detector_rmse": rmse(target, reference),
        "validation": {"previous": baseline["validation"][method], "visual": error},
        "redetected": {"previous": rmse(old, target), "visual": rmse(visual, target)},
        "translated": {
            "previous": rmse(old, reference),
            "visual": rmse(visual, reference),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )
