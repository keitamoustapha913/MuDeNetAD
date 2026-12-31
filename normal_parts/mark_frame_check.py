"""Check the exact pixels presented to the mark detector after quarter turns."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals, read
from .mark_frame import MarkFrame
from .role_vacancy_check import GROUPS


def training_check(images):
    baseline = MarkFrame.fit(images)
    canonical = baseline.training(images)
    turns = []
    for k in range(4):
        batch = np.rot90(images, k, axes=(1, 2))
        frame = MarkFrame.fit(batch)
        turns.append(frame.turns)
        if not np.array_equal(frame.reference, baseline.reference):
            raise ValueError(f"Different training reference after {k} turns")
        if not np.array_equal(frame.training(batch), canonical):
            raise ValueError(f"Different training pixels after {k} turns")
    return baseline, turns


def check_images(frame, images):
    count = different = changed = 0
    for image in images:
        count += 1
        ref, direction = frame.align(image)
        changed += direction != frame.turns
        for k in (1, 2, 3):
            aligned, turn = frame.align(np.rot90(image, k))
            different += not np.array_equal(aligned, ref)
            if not np.array_equal(np.rot90(aligned, -turn - k), image):
                raise ValueError("Inverse alignment did not restore original pixels")
    return {"photos": count, "adjusted": changed, "mismatched_views": different}


def audit(root):
    train = load_normals(root / "train/good")
    frame, turns = training_check(train)
    valid = load_normals(root / "validation/good")
    test = (read(p) for g in GROUPS for p in sorted((root / "test" / g).glob("*.png")))
    return {
        "train": len(train),
        "turns": turns,
        "validation": check_images(frame, valid),
        "test": check_images(frame, test),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    for root in args.roots:
        print(json.dumps([root.name, audit(root)]), flush=True)
