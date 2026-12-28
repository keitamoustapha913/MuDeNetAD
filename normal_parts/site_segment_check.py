"""Evaluate without fitting neural weights on the product being tested."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS, audit
from .grid_context import describe
from .site_agreement import Agreement
from .site_agreement_check import normal, overlap
from .site_segment import calibrate, evidence, fit, masks, samples, scores
from .site_segment_extent import Extent


def run(roots):
    if len(roots) != 5 or {p.name for p in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections")
    groups = {}
    for root in roots:
        model = Agreement(normal(root, "train"))
        groups[root] = model, samples(model, normal(root, "validation"))
        print(root.name, "ready", flush=True)
    labels = ("local", "uniform", "local42", "local7", "context42", "context7")
    names = list(labels) + [
        f"{method}_{name}" for method in ("area", "standard") for name in labels
    ]
    records = [{} for _ in names]
    recalls = []
    for root, (model, (clean, _, _)) in groups.items():
        training = [v for r, (_, v) in groups.items() if r != root]
        nets = [
            (fit(training, seed, local=local), local)
            for local in (True, False)
            for seed in (42, 7)
        ]
        reference = scores(clean, nets)
        limits = calibrate(reference)
        extents = [Extent(reference, standardize=mode) for mode in (False, True)]
        for record in records:
            record[root.name] = {}
        rows = []
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            s = scores(evidence(model, describe(im))[None], nets)[0]
            shape = im.shape[:2]
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            if group == "logical_anomalies":
                rows.append(overlap(s, truth))
            size = int(truth.sum())
            proposals = [(s, limits)] + [ext.apply(s) for ext in extents]
            predictions = (
                m for field, bounds in proposals for m in masks(field, bounds, shape)
            )
            for record, m in zip(records, predictions, strict=True):
                record[root.name][group + "/" + path.stem] = [
                    size,
                    int((truth & m).sum()),
                    int(m.sum()),
                ]
        print(root.name, "recall", len(rows), np.mean(rows, 0), flush=True)
        recalls.extend(rows)
    print("overall recall", np.mean(recalls, 0))
    for label, record in zip(names, records, strict=True):
        for name, g, row in audit(record):
            if name == "all" or g == "logical_anomalies" and "context" in label:
                print(label, name, g, row, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
