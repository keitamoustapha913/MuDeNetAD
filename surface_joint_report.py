"""Cross-check direct five-product reviews with pixel histograms and replay."""

import json
import sys
from pathlib import Path

import numpy as np

from normal_parts.live_evaluate import TARGETS, report
from surface_joint import SEEDS
from surface_transfer_joint import audit as replay
from surface_transfer_joint import baseline


def checked(row, prior, expected):
    product, seed, n, fits, changes, added, metrics = row
    if (
        seed != 42
        or n != len(prior)
        or not (changes.keys() | added.keys()) <= prior.keys()
        or changes.keys() & added.keys()
    ):
        raise ValueError("Invalid source or overlap")
    if fits and (
        len(set(fits)) < 2 or fits != sorted(set(fits)) or not set(fits) <= set(SEEDS)
    ):
        raise ValueError("Invalid surface fits")
    if added and not fits:
        raise ValueError("No surface fit")
    for key, (a, h, p) in (changes | added).items():
        if (
            a != prior[key][0]
            or not 0 <= h <= min(a, p)
            or not p
            or bool(prior[key][2]) != (key in changes)
        ):
            raise ValueError("Invalid routing")
    original = report({product: prior | changes})["all"]
    result = prior | changes | added
    scores = report({product: result})["all"]
    for group in TARGETS:
        reference = [
            original[group][k]
            for k in (
                "actual_pixels",
                "correct_pixels",
                "predicted_pixels",
                "count",
                "overlap",
                "mean",
                "healthy",
                "healthy_alarms",
            )
        ]
        if not np.allclose(reference, expected[group], atol=1e-8, rtol=0):
            raise ValueError("Changed joint baseline")
        measured = metrics[group]
        stats = scores[group]
        if measured["images"] != stats["count"] + stats["healthy"]:
            raise ValueError("Different histogram population")
        for metric, field in [
            ("dice", "pooled"),
            ("macro_anomaly_dice", "mean"),
            ("iou", "iou"),
            ("precision", "precision"),
            ("recall", "recall"),
        ]:
            if abs(measured[metric] * 100 - stats[field]) > 1e-8 or not np.isfinite(
                measured[metric]
            ):
                raise ValueError("Histogram disagreement")
        if any(
            not 0 <= measured[k] <= 1
            for k in ("image_auroc", "pixel_auroc", "aupro_30", "pixel_ap")
        ):
            raise ValueError("Invalid ranking metric")
    return result


def audit(rows, root):
    expected, prior = baseline()
    if len(rows) != len(prior) or {r[0] for r in rows} != prior.keys():
        raise ValueError("Incomplete coverage")
    tables = {row[0]: checked(row, prior[row[0]], expected[row[0]]) for row in rows}
    totals = report(tables)
    _, passed, _, groups = next(
        row for row in replay(root) if row[0] == "initial_mixed"
    )
    if totals["passed"] != passed:
        raise ValueError("Different target count")
    for group, g in totals["all"].items():
        actual = [
            g["pooled"],
            g["mean"],
            g["count"] - g["overlap"],
            g["healthy"],
            g["healthy_alarms"],
        ]
        if not np.allclose(actual, groups[group], atol=1e-8, rtol=0):
            raise ValueError("Different final scores")
    return totals, tables


def shortfall(table, group):
    """Split missing Dice points into misses, weak overlap and better overlap."""
    buckets = [[0, 0, 0.0] for _ in range(3)]
    for key, (n, h, p) in table.items():
        if key.split("/")[0] != group:
            continue
        if n <= 0 or not 0 <= h <= min(n, p):
            raise ValueError("Invalid defect counts")
        dice = 2 * h / (n + p)
        index = 0 if not h else 1 if dice < 0.5 else 2
        buckets[index][0] += 1
        buckets[index][1] += n + p - 2 * h
        buckets[index][2] += 1 - dice
    count = sum(row[0] for row in buckets)
    if not count:
        raise ValueError("Missing defects")
    return [(n, errors, round(100 * loss / count, 5)) for n, errors, loss in buckets]


if __name__ == "__main__":
    rows = [json.loads(Path(f"surface_joint_{i}.txt").read_text()) for i in range(5)]
    result, tables = audit(rows, Path(sys.argv[1]))
    for name, groups in (result["products"] | {"all": result["all"]}).items():
        for group, g in groups.items():
            print(
                name,
                group,
                *(
                    round(g[k], 5)
                    for k in (
                        "pooled",
                        "mean",
                        "precision",
                        "recall",
                        "iou",
                        "overlap",
                        "healthy_alarms",
                    )
                ),
            )
    print("passed", result["passed"], result["targets"])
    for product, table in tables.items():
        for group in ("logical_anomalies", "structural_anomalies"):
            print(product, group, shortfall(table, group))
