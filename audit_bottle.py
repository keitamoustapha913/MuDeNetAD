"""Recount pooled pixel Dice from saved predictions and original annotations."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZES = {"good": 94, "logical_anomalies": 142, "structural_anomalies": 94}


def recount(root, maps, report):
    totals = {}
    if report["split"] != "all" or report["train_images"] != 335:
        raise ValueError("Expected the original juice bottle split")
    for group, expected in SIZES.items():
        images = sorted((root / "test" / group).glob("*.png"))
        if len(images) != expected:
            raise ValueError(f"{group} has {len(images)} images, expected {expected}")
        sums = np.zeros((2, 3), dtype=np.int64)
        for f in images:
            with Image.open(maps / group / f.name) as im:
                prediction = np.asarray(im) >= 160
            gt = np.zeros((1600, 800), dtype=bool)
            if group != "good":
                for mask in (root / "ground_truth" / group / f.stem).glob("*.png"):
                    with Image.open(mask) as im:
                        gt |= np.asarray(im) > 0
                if not gt.any():
                    raise ValueError(f"Missing ground truth for {f}")
            reduced = np.asarray(
                Image.fromarray(gt).resize((320, 640), Image.Resampling.NEAREST)
            )
            enlarged = np.asarray(
                Image.fromarray(prediction).resize(
                    (800, 1600), Image.Resampling.NEAREST
                )
            )
            for i, (truth, pred) in enumerate(((reduced, prediction), (gt, enlarged))):
                hits = np.count_nonzero(truth & pred)
                counts = (hits, int(pred.sum()), int(truth.sum()))
                if i == 0:
                    row = report["per_image"][f"{group}/{f.stem}"]
                    if counts != (row["hits"], row["predicted"], row["foreground"]):
                        raise ValueError(f"Pixel counts differ for {f}")
                sums[i] += counts
        totals[group] = sums
    for task in ("logical_anomalies", "structural_anomalies", "combined"):
        counts = (
            sum(totals.values())
            if task == "combined"
            else totals["good"] + totals[task]
        )
        values = 2 * counts[:, 0] / counts[:, 1:].sum(axis=1)
        if abs(values[0] - report["results"][task]["dice"]) > 1e-10:
            raise ValueError(f"Dice differs for {task}")
        print(
            task, f"map Dice {values[0]:.6f}, original-resolution Dice {values[1]:.6f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("maps", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    recount(args.root, args.maps, json.loads(args.report.read_text()))
