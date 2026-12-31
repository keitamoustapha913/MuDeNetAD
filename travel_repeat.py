"""Verify the reviewer on all paired areas. The input masks are area placeholders."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.logical_scan_check import count
from travel_inspector import fit_review


def repeat(root, seed, records):
    model = fit_review(root, seed)
    if model is None:
        raise ValueError("No inventory")
    if records[0] != model.largest_fraction:
        raise ValueError("Changed warning threshold")
    pending = dict(records[2])
    total = 0
    replaced = 0
    for line in Path(f"paired_fresh_{seed}.txt").read_text().splitlines():
        p, key, _, _, _, _, area = line.split()
        if p != root.name:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        prior = np.zeros(image.shape[:2], bool)
        prior.flat[: int(area)] = True
        if prior.sum() != int(area):
            raise ValueError("Invalid area")
        result = model.predict(image, prior)
        total += 1
        if result is prior:
            if key in pending:
                raise ValueError("Skipped broad warning")
            continue
        truth = (
            load_mask(root, path.parent.name, path, prior.shape)
            if path.parent.name != "good"
            else np.zeros_like(prior)
        )
        if list(count(result, truth)) != pending.pop(key)["near"]:
            raise ValueError("Changed correction")
        replaced += 1
    if pending or total == 0:
        raise ValueError("Missing comparisons")
    return total, replaced


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    records = dict(map(json.loads, Path(sys.argv[2]).read_text().splitlines()))[
        root.name
    ]
    for seed in [42, 7]:
        print(seed, *repeat(root, seed, records[str(seed)]), flush=True)
