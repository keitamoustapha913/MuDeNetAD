"""Recount foreground overlap directly from saved maps and LOCO masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import BIN, load_mask

from .partition import indices

GOALS = {"logical_anomalies": 0.8, "combined": 0.8, "structural_anomalies": 0.85}


def audit(root, output):
    report = json.loads((output / "report.json").read_text())
    counts = {}
    for split in ("good", "logical_anomalies", "structural_anomalies"):
        images = sorted((root / "test" / split).glob("*.png"))
        images = [images[i] for i in indices(len(images), report.get("split", "all"))]
        maps = sorted((output / "maps" / split).glob("*.png"))
        if not images or [p.name for p in images] != [p.name for p in maps]:
            raise ValueError(f"Incomplete or stale maps for {split}")
        rows = []
        for path in maps:
            prediction = cv.imread(str(path), cv.IMREAD_UNCHANGED)
            if (
                prediction is None
                or prediction.ndim != 2
                or prediction.dtype != np.uint8
            ):
                raise ValueError(path)
            mask = (
                np.zeros(prediction.shape, bool)
                if split == "good"
                else load_mask(root, split, path, prediction.shape)
            )
            selected = prediction >= BIN
            row = [
                int(np.count_nonzero(selected & mask)),
                int(selected.sum()),
                int(mask.sum()),
            ]
            details = report["per_image"][f"{split}/{path.stem}"]
            if row != [details[k] for k in ("hits", "predicted", "foreground")]:
                raise ValueError(f"Incorrect pixel counts for {path}")
            rows.append(row)
        counts[split] = np.sum(rows, axis=0)
    result = {}
    for split, target in GOALS.items():
        hits, pred, truth = (
            sum(counts.values())
            if split == "combined"
            else counts["good"] + counts[split]
        )
        dice = float(2 * hits / (pred + truth))
        if abs(dice - report["results"][split]["dice"]) > 1e-12:
            raise ValueError(f"Incorrect Dice for {split}")
        result[split] = {
            "dice": dice,
            "passed": dice > target,
            "hits": int(hits),
            "predicted": int(pred),
            "foreground": int(truth),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.output), indent=2))
