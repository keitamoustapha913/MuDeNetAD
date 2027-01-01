"""Compare direct inference with independently recorded stage predictions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_cell_review import ReviewedCells
from context_cells_check import annotations
from context_completion_audit import prior_records
from context_density_audit import summarize
from context_unmix_balance import guarded
from moving_evidence_audit import load
from normal_parts.data import read
from normal_parts.live_evaluate import report
from normal_parts.warning_cache import score


def reference_counts(oval, seed):
    name, records = prior_records()
    [tail] = load("context_tail_results.txt")
    [completion] = load("context_completion_results.txt")
    [bend] = load("context_bend_joint_results.txt")
    [cells] = load("context_cells_results.txt")
    changes = (
        bend[2][seed][1][0] | tail[-1][seed + "_remove"][1][2] | completion[-1][seed][2]
    )
    reference = {
        k: row if row[2] else changes.get(k, row) for k, row in records[seed].items()
    }
    for k, row in oval[2][seed][-1].items():
        if k not in cells[-2]:
            reference[k] = row
    return name, reference


def verify(root, seed):
    train, valid = [
        np.stack([read(p, 320) for p in sorted((root / group / "good").glob("*.png"))])
        for group in ("train", "validation")
    ]
    model = ReviewedCells(train, valid, int(seed))
    paths = sorted((root / "test").glob("*/*.png"))
    shape = read(paths[0]).shape[:2]
    predictions = {}
    for path in paths:
        mask = model.predict(read(path, 320), shape)
        predictions[path.parent.name + "/" + path.stem] = score(
            mask, annotations(root, [path])[0]
        )
    name, reference = reference_counts(guarded(root), seed)
    bad = [k for k, row in predictions.items() if row != reference[k]]
    if bad or reference.keys() != predictions.keys():
        raise ValueError(bad)
    print(
        seed,
        len(predictions),
        "matched",
        *summarize(report({name: predictions})["all"]),
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]), sys.argv[2])
