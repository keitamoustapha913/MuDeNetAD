"""Evaluate external brightness prediction on healthy crops and real damage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_field_regions import resize
from .shared_mobile_sites import chroma, discover
from .shared_pigment_report import recount
from .shared_site_completion import aligned, estimates, fit, masks, size
from .shared_texture_consistency_report import add


def dataset(root):
    paths = sorted(root.glob("train/good/*.png"))[:96]
    validation = sorted(root.glob("validation/good/*.png"))
    train = [chroma(read(p)) for p in paths]
    valid = [chroma(read(p)) for p in validation]
    if not train or not valid:
        raise ValueError("Missing healthy photos")
    cut, n, a, b, active = discover(train, valid)
    eligible = active and a == len(train) and b == len(valid)
    print(root.name, n, a, b, int(eligible), flush=True)
    if not eligible:
        return
    side = size(train, cut)
    data = [item for p in paths for item in aligned(read(p), cut, side)]
    calibration = [list(aligned(read(p), cut, side)) for p in validation]
    tests = []
    coverage = []
    for p in sorted(root.glob("test/*/*.png")):
        label = p.parent.name
        im = read(p)
        shape = im.shape[:2]
        truth = (
            load_mask(root, label, p, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        if label == "structural_anomalies":
            core = resize(chroma(im) > cut, shape)
            halo = cv.dilate(core.astype("B"), np.ones((7, 7), "B")) > 0
            coverage.append([truth.sum(), (truth & core).sum(), (truth & halo).sum()])
        tests.append((label, truth, list(aligned(im, cut, side))))
    print(
        root.name,
        "coverage",
        *np.sum(coverage, 0),
        *(np.array(coverage) == 0).sum(0),
        flush=True,
    )
    return data, calibration, tests, side


def evaluate(root):
    result = dataset(root)
    if result is None:
        return
    data, calibration, tests, side = result
    for seed in (42, 7):
        model = fit(data, seed)
        y, _, probs = estimates(model, [v for group in calibration for v in group])
        print(
            root.name,
            seed,
            "prediction",
            side,
            len(data),
            len(y),
            model[1].sum(),
            *(f"{np.mean((p - y) ** 2):.5f}" for p in probs.values()),
            flush=True,
        )
        reference = [masks(model, group) for group in calibration]
        limits = {k: max(row[k][0] for row in reference) for k in reference[0]}
        rows = {}
        for label, truth, items in tests:
            values = masks(model, items)
            preds = {}
            for key, limit in limits.items():
                output = np.zeros_like(truth)
                if key in values:
                    score, mask, matrix = values[key]
                    output = (
                        cv.warpAffine(
                            mask, matrix, truth.shape[::-1], flags=cv.INTER_NEAREST
                        )
                        > 0
                    )
                preds[key + "_raw"] = output
                preds[key] = (
                    output if key in values and score > limit else np.zeros_like(truth)
                )
            add(rows, label, truth, preds)
        for name, group in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "structural_anomalies"
                ]
            )
            print(root.name, seed, name, recount(group), f"{avg:.3f}", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
