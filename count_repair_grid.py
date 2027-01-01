"""Measure the best binary grid approximation at several spatial resolutions."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from count_repair_bound import optimum
from localization_metrics import load_mask
from normal_parts.data import read


def measure(root):
    result = {}
    for group in ("logical_anomalies", "structural_anomalies"):
        rows = []
        for path in sorted((root / "test" / group).glob("*.png")):
            shape = read(path).shape[:2]
            truth = load_mask(root, group, path, shape).astype(bool)
            row = []
            for side in (32, 64, 128):
                ids = np.arange(side * side, dtype="f").reshape(side, side)
                cells = cv.resize(
                    ids, shape[::-1], interpolation=cv.INTER_NEAREST
                ).astype(int)
                row.append(optimum(cells, truth))
            rows.append(row)
        result[group] = [len(rows), np.mean(rows, axis=0).tolist()]
    return [root.name, result]


if __name__ == "__main__":
    cv.setNumThreads(1)
    print(json.dumps(measure(Path(sys.argv[1]))))
