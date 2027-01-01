"""Compare a location-free model, per-site statistics and neural coordinate fields."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_coordinate_field import Field
from .shared_texture_consistency import describe
from .shared_texture_consistency_report import add, summary


def compare(rows):
    for method, group in rows.items():
        for label in ("logical_anomalies", "structural_anomalies"):
            pairs = [
                (base[2] > 0, row[2] > 0)
                for base, row in zip(rows["global"], group, strict=True)
                if row[0] == label
            ]
            yield f"overlap {method} {label} " + " ".join(
                str(pairs.count(case))
                for case in [(True, True), (False, True), (True, False), (False, False)]
            )


def run(root):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))

    def patches(paths):
        return (describe(read(p)) for p in paths)

    model = Field(patches(train), (42, 7))
    model.calibrate(patches(valid))
    for k, (cut, limit) in model.limits.items():
        yield f"{root.name} calibration {k} {cut:.5f} {limit:.5f}"
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        shape = image.shape[:2]
        pred = dict(model.detect(describe(image), shape))
        label = path.parent.name
        truth = (
            load_mask(root, label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        add(rows, label, truth, pred)
    yield from summary(root.name, rows)
    for line in compare(rows):
        yield f"{root.name} {line}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    roots = list(map(Path, paths))
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    for root in roots:
        for line in run(root):
            print(line, flush=True)
            lines.append(line)
    file = Path("shared_coordinate_field_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
