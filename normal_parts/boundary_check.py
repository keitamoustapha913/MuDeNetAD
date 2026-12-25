"""Measure the contribution of learned texture beyond a one-pixel trim."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .mobile_boundary import merge


def check(root, baseline, updated):
    before, after = [
        json.loads((folder / "report.json").read_text())
        for folder in (baseline, updated)
    ]
    if (
        before["seed"] != after["seed"]
        or before["per_image"].keys() != after["per_image"].keys()
    ):
        raise ValueError("Runs must cover the same images and seed")
    totals = np.zeros((3, 3), dtype=np.int64)
    changed = []
    regressions = []
    for key, row in before["per_image"].items():
        if not key.startswith("structural_anomalies/"):
            continue
        masks = [
            cv.imread(str(folder / "maps" / (key + ".png")), 0) > 0
            for folder in (baseline, updated)
        ]
        original, final = masks
        trimmed = original
        if row["events"] == ["boundary"]:
            trimmed = merge(original, np.zeros(original.shape, "f"))
            changed.append(key)
            if after["per_image"][key]["dice"] < row["dice"]:
                regressions.append(key)
        elif not np.array_equal(original, final):
            raise ValueError(f"Unrelated prediction changed at {key}")
        truth = load_mask(
            root, "structural_anomalies", Path(key + ".png"), original.shape
        )
        for total, mask in zip(totals, (original, trimmed, final), strict=True):
            total += [(mask & truth).sum(), mask.sum(), truth.sum()]
    # The pooled structural score also includes false alarms on good images.
    for key, row in before["per_image"].items():
        if key.startswith("good/"):
            if row != after["per_image"][key]:
                raise ValueError("Normal decisions changed")
            totals[:, 1] += row["predicted"]
    result = {"boundary_images": len(changed), "regressions": regressions}
    for name, (hits, predicted, foreground) in zip(
        ("original", "trim", "learned"), totals, strict=True
    ):
        result[name] = {
            "hits": int(hits),
            "predicted": int(predicted),
            "foreground": int(foreground),
            "dice": float(2 * hits / (predicted + foreground)),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "updated"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.root, args.baseline, args.updated), indent=2, allow_nan=False
        )
    )
