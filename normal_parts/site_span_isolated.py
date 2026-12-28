"""Evaluate alternate endpoint predictions with the same detected locations."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import extent_dense
from .data import load_normals, read
from .five_product_audit import metrics
from .site_span_partner import Span, repair


def run(train, val, test, root):
    for seed in (42, 7):
        model = Span.learn(train, val, seed)
        if model is None:
            continue
        results = {n: [] for n in ("assignment", "regression", "nearest")}
        for key, image in test:
            group = key.split("/")[0]
            shape = image.shape[:2]
            record = extent_dense.observe(image, model.dense)
            patterns = model.dense[-1]
            masks = [extent_dense.outline(shape, record, model.limits, patterns)]
            masks.extend(
                repair(record, model.limits, patterns, partner, shape)
                for partner in (model.partner, None)
            )
            truth = (
                load_mask(root, group, root / "test" / (key + ".png"), shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for name, m in zip(results, masks, strict=True):
                results[name].append(
                    (group, (int(truth.sum()), int((m & truth).sum()), int(m.sum())))
                )
        for name, data in results.items():
            print(
                seed,
                name,
                [
                    metrics([(g, v) for g, v in data if g != exclude], 80)
                    for exclude in ("structural_anomalies", "logical_anomalies", "")
                ],
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    test = [
        (p.parent.name + "/" + p.stem, read(p))
        for p in sorted(root.glob("test/*/*.png"))
    ]
    run(train, val, test, root)
