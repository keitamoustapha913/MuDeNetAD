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
from .span_intrusion import Intrusion, outline, peak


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


def shifted(detector, patches):
    """Measure pixel overlap on translated rectangles from separate normal photos."""
    width = detector.width
    height, length = round(1.5 * width), 2 * width
    shifts = [
        (0, height),
        (round(1.2 * width), 0),
        (round(0.7 * width), -round(1.1 * width)),
    ]
    results = {}
    for shift in shifts:
        rng = np.random.default_rng(2027)
        dice = []
        for patch in patches:
            if min(patch.shape[:2]) <= 4 * width:
                continue
            y, x = rng.integers(width, np.array(patch.shape[:2]) - 3 * width)
            z = np.s_[y : y + height, x : x + length]
            image = patch.copy()
            image[z] = np.roll(patch, shift, axis=(0, 1))[z]
            target = np.zeros(patch.shape[:2], bool)
            target[z] = True
            truth = target.repeat(2, 0).repeat(2, 1)
            score = detector.network(image)
            value, pt = peak(score, width)
            mask = (
                outline(truth.shape, 0, score, pt) if value > detector.limit else None
            )
            dice.append(
                0.0
                if mask is None
                else 200 * float((truth & mask).sum()) / (truth.sum() + mask.sum())
            )
        results[str(shift)] = [
            len(dice),
            int(np.count_nonzero(dice)),
            round(float(np.mean(dice)), 3) if dice else None,
        ]
    return results


def contrasts(root, seed):
    data = paths.normal_data(root)
    if data is None:
        return None
    results = {}
    for context in (False, True):
        for copies in (False, True):
            model = Intrusion.fit(data, seed, context=context, copies=copies, steps=700)
            if model is None:
                return None
            name = ("wide" if context else "narrow") + (
                "_copies" if copies else "_noise"
            )
            results[name] = controls(model, data[1]["validation"])
    return results


def measure(root, seed, *, context=False):
    data = paths.normal_data(root)
    detector = Intrusion.fit(data, seed, context=context)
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
    patches = []
    for path in sorted((root / "test/good").glob("*.png")):
        region = paths.student.crop(np.rot90(paths.read(path), detector.turns))
        if region is not None:
            patches.append(region[1])
    return {
        "shifted": shifted(detector, patches),
        "controls": controls(detector, data[1]["validation"]),
        "width": detector.width,
        "limit": detector.limit,
        "proposals": proposals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--context", action="store_true")
    mode.add_argument("--contrasts", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: contrasts(r, args.seed)
                if args.contrasts
                else measure(r, args.seed, context=args.context)
                for r in args.roots
            },
            allow_nan=False,
        )
    )
