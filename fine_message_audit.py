"""Measure the effect of learned edge information on paired test images."""

import json
import sys
from pathlib import Path

from dense_region_audit import dice
from fine_support_audit import read


def compare(first, second, group):
    keys = sorted(k for k in first.keys() | second.keys() if k.startswith(group + "/"))
    gains = losses = added = lost = 0
    delta = 0.0
    for key in keys:
        n = (first.get(key) or second[key])[0]
        a = first.get(key, [n, 0, 0])
        b = second.get(key, [n, 0, 0])
        if n <= 0 or a[0] != b[0]:
            raise ValueError("Invalid annotation")
        diff = dice(b) - dice(a)
        delta += diff
        gains += int(diff > 0)
        losses += int(diff < 0)
        added += int(a[1] == 0 and b[1] > 0)
        lost += int(a[1] > 0 and b[1] == 0)
    return {
        "improved": gains,
        "worsened": losses,
        "new_hits": added,
        "lost_hits": lost,
        "sum_dice_change": delta,
    }


def aggregate(products, method, group):
    rows = [product["results"][method][group] for product in products.values()]

    def total(name):
        return sum(row[name] for row in rows)

    return {
        "pooled": 200
        * total("correct_pixels")
        / (total("actual_pixels") + total("predicted_pixels")),
        "mean": sum(row["mean"] * row["count"] for row in rows) / total("count"),
        "overlap": total("overlap"),
        "count": total("count"),
        "healthy_alarms": total("healthy_alarms"),
    }


def check(previous, current):
    before, after = read(previous), read(current)
    if len(before) != 5 or before.keys() != after.keys():
        raise ValueError("Expected five paired products")
    values = {k: {} for k in ("raw", "neighbors", "edges")}
    for product, r in after.items():
        if set(r["results"]) != set(values) or set(r["limits"]) != set(values):
            raise ValueError("Missing or unexpected refinement")
        control = before[product]
        if (
            control["limit"] != r["limits"]["raw"]
            or control["results"]["standard"] != r["results"]["raw"]
        ):
            raise ValueError("Raw boundary fit did not reproduce")
        for method, row in r["results"].items():
            for image, counts in row["alerts"].items():
                values[method][image + "/" + product] = counts
    differences = {
        group: {
            a + "_" + b: compare(values[a], values[b], group)
            for a, b in [("raw", "neighbors"), ("neighbors", "edges"), ("raw", "edges")]
        }
        for group in ("logical_anomalies", "structural_anomalies")
    }

    summaries = {
        group: {method: aggregate(after, method, group) for method in values}
        for group in ("logical_anomalies", "structural_anomalies", "combined")
    }
    for group, changes in differences.items():
        for pair, delta in changes.items():
            a, b = pair.split("_")
            x, y = summaries[group][a], summaries[group][b]
            if (
                abs((y["mean"] - x["mean"]) * x["count"] - delta["sum_dice_change"])
                > 1e-6
                or y["overlap"] - x["overlap"] != delta["new_hits"] - delta["lost_hits"]
            ):
                raise ValueError("Aggregate results disagree with changes")
    return {"changes": differences, "summaries": summaries}


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), allow_nan=False))
