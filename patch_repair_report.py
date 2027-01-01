"""Reconcile calibration and baseline masks, then pool per-collection counts."""

import json
from pathlib import Path

import numpy as np

from count_repair_report import groups

METHODS = ("count32", "position32", "sum32", "position64", "sum64")
CATEGORIES = ("logical_anomalies", "structural_anomalies", "combined")


def check(row, old, expected=METHODS):
    limits, methods = row[4:]
    if (
        row[:4] != old[:4]
        or set(methods) != set(expected)
        or limits.keys() != methods.keys()
    ):
        raise ValueError("Different fit")
    if not np.isclose(limits["count32"][1], old[5][2], rtol=0, atol=1e-5):
        raise ValueError("Different calibration")
    for key, summary in methods.items():
        low, high = limits[key]
        if (
            not np.isfinite([low, high]).all()
            or high < low
            or set(summary) != set(CATEGORIES)
        ):
            raise ValueError("Invalid record")
        for category, v in summary.items():
            ref = old[6]["global_grown"][category][:8]
            if key == "count32":
                product, seed, _, low, rows = json.loads(
                    Path("patch_calibration.txt").read_text()
                )
                difference = 0
                if row[:2] == [product, seed] and category != "structural_anomalies":
                    if low != limits[key][0] or any(
                        r[:2] != r[2:] for r in rows.values()
                    ):
                        raise ValueError("Unexplained calibration change")
                    difference = sum(r[1] - r[0] for r in rows.values())
                if (
                    v[:3] != ref[:3]
                    or v[3] - ref[3] != difference
                    or v[4:7] != ref[4:7]
                    or abs(v[7] - ref[7]) > 1e-5 * abs(difference)
                ):
                    raise ValueError("Changed count baseline")
            total, actual, hit, area, located, healthy, alarms, mean = v
            if (
                v[:2] != ref[:2]
                or healthy != ref[5]
                or not 0 <= located <= min(hit, total)
                or not 0 <= hit <= min(actual, area)
                or not 0 <= alarms <= healthy
                or not 0 <= mean <= 100
            ):
                raise ValueError("Invalid counts")
        a, b, c = [summary[k] for k in CATEGORIES]
        if (
            any(a[i] + b[i] != c[i] for i in [0, 1, 2, 4])
            or not a[6] == b[6] == c[6]
            or a[3] + b[3] - c[3] < c[6]
        ):
            raise ValueError("Inconsistent totals")


def pool(rows):
    n, a, h, p, l, _, alarms, _ = np.sum(rows, axis=0)
    return [
        round(float(200 * h / (a + p)), 4),
        round(float(sum(r[0] * r[7] for r in rows) / n), 4),
        int(l),
        int(alarms),
    ]


def audit(scaled=False):
    methods = (*METHODS, "scaled") if scaled else METHODS
    prefix = "scaled_repair" if scaled else "patch_repair"
    reference = dict(groups())["learned"]
    for seed in (42, 7):
        data = {}
        for old in reference:
            if old[1] != seed:
                continue
            path = Path(f"{prefix}_{old[0]}.txt")
            fits = list(map(json.loads, path.read_text().splitlines()))
            if len(fits) != 2:
                raise ValueError("Expected two fits")
            row = fits[(42, 7).index(seed)]
            check(row, old, methods)
            if scaled:
                other = Path(f"patch_repair_{old[0]}.txt")
                control = json.loads(
                    other.read_text().splitlines()[(42, 7).index(seed)]
                )
                if any(row[i]["count32"] != control[i]["count32"] for i in (4, 5)):
                    raise ValueError("Inconsistent rerun baseline")
            data[row[0]] = row[-1]
        if len(data) != 5:
            raise ValueError("Missing collection")
        for method in methods:
            yield (
                seed,
                method,
                {
                    p: [pool([v[method][k]]) for k in CATEGORIES]
                    for p, v in data.items()
                },
                [pool([v[method][k] for v in data.values()]) for k in CATEGORIES],
            )


if __name__ == "__main__":
    for scaled in (False, True):
        for s, k, products, pooled in audit(scaled):
            print("scaled" if scaled else "raw", s, k, *pooled)
