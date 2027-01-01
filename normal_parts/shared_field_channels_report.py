"""Compare channel aggregation on identical images, grid coordinates and decision rules."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_coordinate_field import Field
from .shared_field_cache import paths
from .shared_field_channels import Channels, Review, combine
from .shared_field_regions import regions, resize
from .shared_texture_consistency import describe
from .shared_texture_consistency_report import add, summary


def audit(review, m, shape, truth):
    # Diagnose the first candidate stage before ranking or applying a photo limit.
    labels, _ = regions((m - review.decision.cut["raw"]).clip(min=0))
    candidates = resize(labels > 0, shape)
    return np.array(
        [
            int((candidates & truth).any()),
            int((candidates & truth).sum()),
            int(candidates.sum()),
        ]
    )


def evaluate(root, capture=None):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid, test = paths(root)
    features = [describe(read(p)) for p in train]
    field = Field(features, (42, 7))
    models = {seed: Channels(field, features, seed) for seed in [42, 7]}
    del features
    samples = {seed: [] for seed in models}
    for path in valid:
        x = describe(read(path))
        for seed, model in models.items():
            samples[seed].append(model.maps(x))
    gates = {
        seed: {key: Review(np.stack([v[key] for v in values])) for key in values[0]}
        for seed, values in samples.items()
    }
    del samples
    rows = {seed: {} for seed in models}
    counts = {seed: {} for seed in models}
    for path in test:
        image = read(path)
        shape = image.shape[:2]
        x = describe(image)
        label = path.parent.name
        truth = (
            load_mask(root, label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        for seed, model in models.items():
            maps = model.maps(x)
            masks = combine({k: gates[seed][k].detect(m) for k, m in maps.items()})
            if capture is not None:
                capture(seed, path, shape, masks)
            add(
                rows[seed],
                label,
                truth,
                {k: resize(m, shape) for k, m in masks.items()},
            )
            if label == "structural_anomalies":
                for k, m in maps.items():
                    counts[seed].setdefault(k, np.zeros(3, np.int64))
                    counts[seed][k] += audit(gates[seed][k], m, shape, truth)
    lines = []
    previous = Path("shared_field_variation_results.txt").read_text().splitlines()
    for seed, group in rows.items():
        prefix = f"{root.name} net{seed}"
        report = list(summary(prefix, group))
        if report[0].replace(" mean ", " after_both_high ") not in previous:
            raise ValueError(f"Original benchmark changed: {report[0]}")
        lines.extend(report)
        for key, values in counts[seed].items():
            lines.append(f"{prefix} candidates {key} " + " ".join(map(str, values)))
    return lines


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    roots = list(map(Path, args))
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for report in pool.map(evaluate, roots):
            print("\n".join(report), flush=True)
            lines.extend(report)
    file = Path("shared_field_channels_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
