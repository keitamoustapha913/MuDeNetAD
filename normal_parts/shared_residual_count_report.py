"""Reproduce the inventory comparison and check prior per-product scores."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_residual_count import Inventory
from .shared_residual_labels_report import recovered
from .shared_residual_sets_report import run


def report(roots):
    previous = Path("shared_residual_overlap_results.txt").read_text().splitlines()
    result = []

    def audit(prefix, rows):
        before = rows["separate"]
        for key in ("all", "template", "complete"):
            after = rows[key]
            hits, half, high, median = recovered(before, after)
            lost = recovered(after, before)[0]
            m = "none" if median is None else f"{median:.3f}"
            result.append(f"{prefix} change {key} {hits} {half} {high} {m} {lost}")

    for line in run(roots, Inventory, audit=audit):
        print(line, flush=True)
        result.append(line)

    def controls(lines):
        return [
            s
            for s in lines
            if " separate " in s and " change " not in s or s.endswith(" inactive")
        ]

    if controls(result) != controls(previous):
        raise ValueError("Earlier length predictions changed")
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    text = report(list(map(Path, paths)))
    file = Path("shared_residual_count_results.txt")
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
