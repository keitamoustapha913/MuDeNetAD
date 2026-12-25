"""Measure recovery of synthetic insertions in unused normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .mobile_transplant import MobileTransplant, edit


def recovery(model, validation, box, radius, seed=128):
    """Paste a normal crop into a different validation image in the learned region."""
    rng = np.random.default_rng(seed)
    left, top, w, h = box
    margin = round(2.5 * radius)
    if min(w, h) < 2 * margin + 72 or len(validation) < 2:
        raise ValueError("Need room for a crop and at least two normal views")
    scores = []
    for i, im in enumerate(validation):
        for j in range(min(10, len(validation) - 1)):
            x = int(rng.integers(left + margin, left + w - margin - 72 + 1))
            y = int(rng.integers(top + margin, top + h - margin - 72 + 1))
            area = np.s_[y : y + 72, x : x + 72]
            obs = im.copy()
            obs[area], target = edit(
                validation[(i + j + 1) % len(validation)][area], im[area], rng
            )
            if target.sum() > 300:
                break
        if target.sum() <= 300:
            continue
        p = model.predict(obs)
        scores.append(
            0 if p is None else 2 * (p[area] * target).sum() / (p.sum() + target.sum())
        )
    return {
        "cases": len(scores),
        "overlap": int(np.count_nonzero(scores)),
        "mean_dice": float(np.mean(scores)) if scores else None,
        "limit": model.limit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text())
    box = report["regions"][0]
    radius = report["mobile_sector"]["radius"]
    images = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    model = MobileTransplant.learn(images, validation, box, radius, report["seed"])
    print(json.dumps(recovery(model, validation, box, radius), allow_nan=False))
