"""Test discovered partitions and measure standalone logical masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .logical_scan_results import summarize
from .partition_seam import PartitionDetector


def run(root, seed):
    model = PartitionDetector.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model is None:
        return None
    seam = model.seam
    rows = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for p in sorted((root / "test" / group).glob("*.png")):
            im = read(p)
            proposals = model.masks(im)
            truth = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            rows[group + "/" + p.stem] = {
                k: count(m, truth) for k, m in proposals.items()
            }
    return {
        "fit": model.material.evidence,
        "area": int(im.shape[0] * im.shape[1]),
        "centers": seam.centers.tolist(),
        "widths": seam.widths.tolist(),
        "reports": {
            k: summarize({key: v[k] for key, v in rows.items()})
            for k in next(iter(rows.values()))
        },
        "images": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), separators=(",", ":"), allow_nan=False))
