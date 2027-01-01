"""Reproduce the healthy pseudo-label comparison and verify its baseline."""

import sys
from pathlib import Path
from statistics import median

import cv2 as cv
import torch

from .shared_residual_labels import Review
from .shared_residual_sets_report import run


def recovered(before, after):
    values = []
    for old, new in zip(before, after, strict=True):
        if old[:2] != new[:2]:
            raise ValueError("Mismatched ground truth")
        label, actual, hit, predicted = new
        if label == "logical_anomalies" and old[2] == 0 and hit > 0:
            values.append(200 * float(hit) / (actual + predicted))
    return (
        len(values),
        sum(v > 50 for v in values),
        sum(v > 80 for v in values),
        median(values) if values else None,
    )


def audit(prefix, rows):
    key = "agreement" if "agreement" in rows else "confirmed"
    print(prefix, key, "recovered", *recovered(rows["original"], rows[key]), flush=True)


def report(roots, model=Review):
    previous = Path("shared_residual_lengths_results.txt").read_text().splitlines()
    result = []
    for line in run(roots, model, audit=audit):
        print(line, flush=True)
        result.append(line)
    baseline = [
        s.replace(" original ", " complete ")
        for s in result
        if " original " in s or s.endswith(" inactive") or " lengths " in s
    ]
    if baseline != [
        s
        for s in previous
        if " complete " in s or s.endswith(" inactive") or " lengths " in s
    ]:
        raise ValueError("Previous length review changed")
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    model = Review
    if mode.startswith("overlap-"):
        from .shared_residual_overlap import Overlap

        model = Overlap
        mode = mode.removeprefix("overlap-")
    text = report(list(map(Path, paths)), model)
    file = Path(
        "shared_residual_labels_results.txt"
        if model is Review
        else "shared_residual_overlap_results.txt"
    )
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
