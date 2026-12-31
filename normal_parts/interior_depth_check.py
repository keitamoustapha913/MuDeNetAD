"""Recount real proposals and simulated color loss on unedited backgrounds."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import interior_depth as depth
from . import interior_scales as scales
from .data import load_normals, read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def challenge(image, crop, eligible, rng, *, rectangles=False):
    points = np.argwhere(eligible)
    if not len(points):
        return None
    y, x = points[rng.integers(len(points))] * 3
    target = np.zeros(image.shape[:2], bool)
    patch = image[crop]
    yy, xx = np.indices(patch.shape[:2])
    if rectangles:
        angle = rng.uniform(-np.pi, np.pi)
        u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
        v = (yy - y) * np.cos(angle) - (xx - x) * np.sin(angle)
        target[crop] = (abs(u) < rng.integers(14, 32)) & (abs(v) < rng.integers(5, 14))
    else:
        target[crop] = np.hypot(yy - y, xx - x) < rng.integers(10, 25)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    out = image.copy()
    out[target] = (
        0.25 * image[target] + 0.75 * gray[target, None]
        if rectangles
        else gray[target, None]
    )
    return out, target


def measure(root, *, rectangles=False):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    fitted = depth.flow.fit_density(train)
    if fitted is None:
        return None
    mask, models = fitted
    crop = depth.flow.region(mask)
    part = mask[crop]
    limit = scales.margin((im[crop] for im in train), part)
    if limit is None or limit <= 0:
        return None
    gates = {"rule": scales.reference_gate(part, limit)}
    for name in ("clean", "paired"):
        gates[name] = depth.fit(train, valid, mask, limit, augment=name == "paired")
    checks = {k: scales.detector(valid, mask, models, g) for k, g in gates.items()}
    result = {k: {} for k in gates}
    stress = {k: [] for k in gates}
    rng = np.random.default_rng(91)
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            blank = np.zeros(image.shape[:2], bool)
            key = group + "/" + path.stem
            for name, check in checks.items():
                proposal = check(image, blank)
                if proposal.any():
                    gt = (
                        blank
                        if group == "good"
                        else load_mask(root, group, path, blank.shape)
                    )
                    result[name][key] = count(proposal, gt)
            if group != "good":
                continue
            eligible = part[::3, ::3] & gates["rule"](image[crop])
            edit = challenge(image, crop, eligible, rng, rectangles=rectangles)
            if edit is None:
                continue
            altered, target = edit
            affected = target[crop][::3, ::3] & eligible
            for name, check in checks.items():
                inside = gates[name](altered[crop])
                counts = count(check(altered, blank), target)
                stress[name].append(
                    [key, int(affected.sum()), int((affected & inside).sum()), *counts]
                )
    result["stress"] = stress
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--rectangles", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r, rectangles=args.rectangles) for r in args.roots},
            separators=(",", ":"),
        )
    )
