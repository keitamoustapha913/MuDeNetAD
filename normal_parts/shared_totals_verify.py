"""Refit on three collections and verify single-image inference on two others."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .conserved_check import load
from .data import read
from .shared_totals import SharedDetector
from .shared_totals_report import data
from .warning_cache import score


def verify(roots, seed):
    rows, _ = data(seed, "transfer")

    def bank(root, split):
        return load(sorted((root / split / "good").glob("*.png")))

    detector = SharedDetector.learn([bank(p, "train") for p in roots[:3]], seed)
    results = {}
    for root in roots[3:]:
        cal = detector.calibrate(bank(root, "train"), bank(root, "validation"))
        actual = {}
        for path in sorted((root / "test").glob("*/*.png")):
            im = read(path)
            mask = detector.predict(im, cal)
            truth = (
                np.zeros_like(mask)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, mask.shape)
            )
            actual[path.parent.name + "/" + path.stem] = score(mask, truth)
        results[root.name] = actual
    for p, actual in results.items():
        expected = {
            k: [n, *options.get("intact_support1", [0, 0])]
            for k, (n, options) in rows[p].items()
        }
        if actual != expected:
            raise ValueError((p, [k for k in actual if actual[k] != expected[k]]))
        print(seed, p, len(actual))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(list(map(Path, sys.argv[2:])), int(sys.argv[1]))
