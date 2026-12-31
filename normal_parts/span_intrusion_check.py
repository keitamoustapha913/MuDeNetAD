"""Score span proposals before checking for prior warnings."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import path_palette as paths
from .logical_scan_check import count
from .span_intrusion import Intrusion, peak


def controls(detector, images):
    """Probe different textures on held-out crops, keeping the threshold fixed."""
    width = detector.width
    height, length = round(1.5 * width), 2 * width
    results = {}
    for kind in ("smooth", "texture", "copy"):
        rng = np.random.default_rng(2026)
        hits = trials = 0
        for image in images:
            _, patch = paths.student.crop(image)
            if min(patch.shape[:2]) <= 4 * width:
                continue
            y, x = rng.integers(width, np.array(patch.shape[:2]) - 3 * width)
            z = np.s_[y : y + height, x : x + length]
            im = patch.copy()
            if kind == "smooth":
                im[z] = np.median(patch, axis=(0, 1))
            elif kind == "texture":
                im[z] = rng.integers(0, 256, (height, length, 3))
            else:
                im[z] = np.roll(patch, height, axis=1)[z]
            value, (py, px) = peak(detector.network(im), width)
            hits += int(
                value > detector.limit and y <= py < y + height and x <= px < x + length
            )
            trials += 1
        results[kind] = [hits, trials]
    return results


def measure(root, seed):
    data = paths.normal_data(root)
    detector = Intrusion.fit(data, seed)
    if detector is None:
        return None
    proposals = {}
    for group in paths.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            mask = detector.propose(paths.read(path))
            if mask is None:
                continue
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            proposals[group + "/" + path.stem] = count(mask, truth)
    return {
        "controls": controls(detector, data[1]["validation"]),
        "width": detector.width,
        "limit": detector.limit,
        "proposals": proposals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({r.name: measure(r, args.seed) for r in args.roots}, allow_nan=False)
    )
