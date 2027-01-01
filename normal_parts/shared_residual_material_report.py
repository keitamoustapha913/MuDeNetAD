"""Reproduce the unexplained material study and compare changed masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_residual_material import Material, combine
from .shared_residual_repair import Repair
from .shared_residual_repair_report import differences
from .shared_residual_sets_report import run


def report(roots, capture=None):
    previous = Path("shared_residual_repair_results.txt").read_text().splitlines()
    result = []

    def audit(prefix, rows):
        for line in differences(rows["baseline"], rows["material_grown"]):
            result.append(f"{prefix} change {line}")

    for line in run(
        roots, Material, audit=audit, review=Repair, combine=combine, capture=capture
    ):
        print(line, flush=True)
        result.append(line)
    baseline = [
        s.replace(" baseline ", " complete ")
        for s in result
        if " baseline " in s or s.endswith(" inactive") or " inventory " in s
    ]
    if baseline != [
        s
        for s in previous
        if " change " not in s
        and (" complete " in s or s.endswith(" inactive") or " inventory " in s)
    ]:
        raise ValueError("Inventory results changed")
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    text = report(list(map(Path, paths)))
    file = Path("shared_residual_material_results.txt")
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
