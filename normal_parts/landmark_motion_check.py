"""Re-pair landmarks within normal appearance groups to test component discovery."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals, register
from .discovery import appearance_modes
from .landmark_motion import motion_box, within_mode
from .landmark_targets import correspondence


def check(train, seed):
    model = learn_landmarks(train, seed, refine=True)
    if model is None:
        raise ValueError("No recurring landmarks")
    images, _, shifts = register(train)
    labels = appearance_modes(images, seed)
    points = (
        correspondence(np.stack([model.locate(im)[0][: model.count] for im in train]))
        + shifts[:, None]
    )
    baseline = within_mode(images, labels)
    radius = getattr(model, "radius", 3) * (max(train[0].shape[:2]) / 96)
    rng = np.random.default_rng(seed)
    rows = []
    for slot in points.transpose(1, 0, 2):
        shuffled = slot.copy()
        for k in np.unique(labels):
            shuffled[labels == k] = rng.permutation(slot[labels == k])
        rows.append(
            {
                "matched": motion_box(images, labels, slot, baseline, radius),
                "shuffled": motion_box(images, labels, shuffled, baseline, radius),
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(check(load_normals(args.root / "train/good"), args.seed)))
