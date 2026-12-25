"""Probe a fitted join detector with normal calibration masks and controlled edits."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .continuity import profile
from .data import load_normals, read
from .join import JoinDetector, field, field_peak
from .landmark_inventory import LandmarkInventory
from .landmark_pair import LandmarkPair


def probes(mask, width, index):
    """Use integer translations at several locations without the training generator."""
    center = mask.shape[1] * (1 + index % 3) // 4
    sign = 1 if index % 2 else -1
    step = sign * width
    shifted = np.roll(mask, step, axis=0)
    blank = np.zeros_like(mask)
    yield "intact", mask, blank
    yield "translated", shifted, blank
    left, right = center - width, center + width
    interval = slice(left, right)
    overlap = mask.copy()
    overlap[:, left:] |= shifted[:, left:]
    overlap[:, right:] = shifted[:, right:]
    target = blank.copy()
    target[:, interval] = overlap[:, interval]
    yield "overlap", overlap, target
    fragment = blank.copy()
    fragment[:, interval] = np.roll(mask[:, interval], 2 * step, axis=0)
    yield "fragment", mask | fragment, fragment
    for name, distance in (("small_step", step // 2), ("step", step)):
        jump = mask.copy()
        jump[:, center:] = np.roll(mask[:, center:], distance, axis=0)
        yield name, jump, None


def measure(detector, masks):
    results = {}
    for i, mask in enumerate(masks):
        for name, sample, target in probes(mask, detector.margin, i):
            pred = detector.detect(sample)
            row = results.setdefault(name, {"images": 0, "alarms": 0})
            row["images"] += 1
            row["alarms"] += int(pred is not None)
            if target is not None and target.any():
                if pred is None:
                    pred = np.zeros_like(target)
                row["mean_dice"] = row.get("mean_dice", 0) + float(
                    2 * (pred & target).sum() / (pred.sum() + target.sum())
                )
    for row in results.values():
        if "mean_dice" in row:
            row["mean_dice"] /= row["images"]
    return results


def candidates(root, pair, detector):
    """Count alarms before competing decisions, without reading annotations."""
    eligible = normal = profiles = fields = 0
    normal_alarms = [0, 0, 0]
    both = []
    for path in sorted((root / "test").glob("*/*.png")):
        z, points = pair.locate(read(path))
        if len(points) != 2 or points[1, 0] - points[0, 0] < pair.gap_limit:
            continue
        item = pair.observe(z, points)
        if not 0.35 * pair.density < item.density < 1.5 * pair.density:
            continue
        mask = item.middle > 0
        a = detector.peak(profile(mask)) > detector.profile_limit
        b = float(field_peak(field(detector.net, mask))) > detector.field_limit
        profiles += int(a)
        fields += int(b)
        eligible += 1
        if a and b:
            both.append(f"{path.parent.name}/{path.stem}")
        if path.parent.name == "good":
            normal += 1
            for i, flag in enumerate((a, b, a and b)):
                normal_alarms[i] += int(flag)
    return {
        "profile_limit": detector.profile_limit,
        "field_limit": detector.field_limit,
        "eligible": eligible,
        "normal_candidates": normal,
        "profile": profiles,
        "field": fields,
        "normal_alarms": normal_alarms,
        "both": both,
    }


def check(root, seed, initialization, pure_steps=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    layout = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(layout, validation)
    pair = LandmarkPair.learn(inventory, train, validation, seed)
    if pair is None:
        raise ValueError("No compatible landmark pair")

    def spans(images):
        return [pair.observe(*pair.locate(im)).middle > 0 for im in images]

    normal, held = spans(train), spans(validation)
    detector = JoinDetector.learn(
        normal, held, pair.density, initialization, pure_steps=pure_steps
    )
    if detector is None:
        raise ValueError("Insufficient intact spans")
    return {
        "probes": measure(detector, held),
        "candidates": candidates(root, pair, detector),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initialization", type=int)
    parser.add_argument("--pure-steps", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    init = args.seed if args.initialization is None else args.initialization
    print(json.dumps(check(args.root, args.seed, init, args.pure_steps), indent=2))
