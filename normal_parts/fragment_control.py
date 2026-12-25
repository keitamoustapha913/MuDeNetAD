"""Measure the fragment search without neural decisions on full photographs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import BIN, load_mask

from .data import load_normals, read
from .zone_contrast import ZoneContrast
from .zone_fragment import ZoneFragment


def measure(root, baseline):
    """Use only the previous model's routing decisions, before reading any annotations."""
    report = json.loads((baseline / "report.json").read_text())
    if report.get("inventory_method") != "support" or report.get("split") != "all":
        raise ValueError("Expected a complete repeated-zone baseline")
    if any("zone_fragment" in row["events"] for row in report["per_image"].values()):
        raise ValueError("Use the baseline with fragment recognition disabled")
    model = ZoneFragment()
    model.net = None
    model.contrast = ZoneContrast.learn(
        load_normals(root / "train/good"), report["regions"]
    )
    if model.contrast is None:
        raise ValueError("No stable contrast")
    model.limit = max(
        model.response(im)[0] for im in load_normals(root / "validation/good")
    )
    result = {"validation_limit": float(model.limit)}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        rows = []
        changed = []
        for path in sorted((root / "test" / group).glob("*.png")):
            key = f"{group}/{path.stem}"
            events = report["per_image"][key]["events"]
            mask = None
            if events in (
                [],
                ["zone_contrast"],
                ["zone_completion"],
                ["zone_silhouette"],
                ["zone_extension"],
            ):
                mask = model.predict(read(path))
            if mask is None:
                mask = (
                    cv.imread(
                        str(baseline / "maps" / group / path.name), cv.IMREAD_GRAYSCALE
                    )
                    >= BIN
                )
            else:
                changed.append(key)
            gt = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            rows.append((int((mask & gt).sum()), int(mask.sum()), int(gt.sum())))
        hits, pred, truth = map(int, np.sum(rows, axis=0))
        result[group] = {
            "hits": hits,
            "predicted": pred,
            "foreground": truth,
            "proposals": changed,
            "alarms": sum(int(p > 0) for _, p, _ in rows),
            "misses": sum(int(h == 0 and t > 0) for h, _, t in rows),
        }
    normal = result["good"]["predicted"]
    for group in ("logical_anomalies", "structural_anomalies"):
        row = result[group]
        row["dice"] = 2 * row["hits"] / (normal + row["predicted"] + row["foreground"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(measure(args.root, args.baseline), indent=2, allow_nan=False))
