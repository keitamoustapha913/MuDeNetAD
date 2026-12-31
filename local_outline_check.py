"""Record every fine prediction before comparing against other models."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from local_outline import LocalOutline
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.logical_scan_check import count


def check(root):
    def normals(split):
        return (read(p) for p in sorted((root / split / "good").glob("*.png")))

    model = LocalOutline(normals("train"), normals("validation"))
    rows = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for p in sorted((root / "test" / group).glob("*.png")):
            mask = model.predict(read(p))
            truth = (
                load_mask(root, group, p, mask.shape)
                if group != "good"
                else np.zeros_like(mask)
            )
            rows[group + "/" + p.stem] = count(mask, truth)
    return {"limit": float(model.limit), "rows": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)
