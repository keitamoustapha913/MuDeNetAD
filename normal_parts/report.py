"""Combine independently audited runs without depending on their local paths."""

import argparse
import json
from pathlib import Path

from .audit import audit


def summarize_run(root, output):
    counts = audit(root, output)
    report = json.loads((output / "report.json").read_text())
    if report.get("split", "all") != "all":
        raise ValueError("A full test run is required")
    result = {
        k: report[k]
        for k in ("seed", "model", "train_images", "validation_images", "results")
    }
    images = report["per_image"]
    expected = {
        f"{split}/{file.stem}"
        for split in ("good", "logical_anomalies", "structural_anomalies")
        for file in (root / "test" / split).glob("*.png")
    }
    if images.keys() != expected:
        raise ValueError("Stale per-image results")
    result["test_images"] = len(images)
    for group, metrics in result["results"].items():
        metrics.update(counts[group])
        defective = [
            v
            for key, v in images.items()
            if v["foreground"] and (group == "combined" or key.startswith(group + "/"))
        ]
        macro = sum(
            2 * r["hits"] / (r["foreground"] + r["predicted"]) for r in defective
        ) / len(defective)
        if abs(macro - metrics["macro_anomaly_dice"]) > 1e-12:
            raise ValueError(f"Incorrect mean per-image Dice for {group}")
        metrics["defective_images"] = len(defective)
        metrics["zero_overlap"] = sum(row["hits"] == 0 for row in defective)
    if "partitions" in report:
        result["partitions"] = {
            name: {group: row["dice"] for group, row in values.items()}
            for name, values in report["partitions"].items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("ROOT", "OUTPUT"),
    )
    args = parser.parse_args()
    runs = {}
    for root, out in args.run:
        if root.name in runs:
            parser.error(f"Duplicate dataset {root.name}")
        runs[root.name] = summarize_run(root, out)
    print(json.dumps(runs, indent=2, allow_nan=False))
