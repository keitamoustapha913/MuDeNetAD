"""Recompute localization metrics and selection decisions from the recorded alerts."""

import json
import sys
from pathlib import Path

from dense_region_audit import audit


def verify_runs(base, report):
    if "42_core" in report:
        expected = {
            seed + "_" + mode
            for seed in ("raw", "42", "7")
            for mode in ("core", "whole")
        }
        if set(report) != expected:
            raise ValueError("Missing fixed-region configuration")
        return {key: audit(base, row) for key, row in report.items()}
    if set(report) != {"42", "13"}:
        raise ValueError("Missing independent pair")
    output = {}
    for pair, row in report.items():
        if "scores" in row:
            scores = row["scores"]
            if set(scores) != {str(i) for i in range(2, 9)}:
                raise ValueError("Missing candidate partition")
            expected = {
                method: int(max(scores, key=lambda k: scores[k][method]))
                for method in ("agreement", "separation", "smoothed")
            }
            expected["fixed"] = 4
            if row["selected"] != expected or set(row["results"]) != set(
                map(str, expected.values())
            ):
                raise ValueError("Selection does not match the recorded scores")
            output[pair] = {k: audit(base, v) for k, v in row["results"].items()}
        else:
            expected_methods = {
                "local",
                "majority",
                "near",
                "local_first",
                "majority_first",
                "local_then_near",
            }
            if set(row) != expected_methods:
                raise ValueError("Missing voting control")
            for group in ("logical_anomalies", "structural_anomalies", "combined"):
                for result in row.values():
                    m = result[group]
                    area = sum(
                        n
                        for key, (n, h, p) in base.items()
                        if group == "combined" or key.startswith(group + "/")
                    )
                    if (
                        m["actual_pixels"] != area
                        or abs(
                            200 * m["correct_pixels"] / (area + m["predicted_pixels"])
                            - m["pooled"]
                        )
                        > 1e-8
                    ):
                        raise ValueError("Inconsistent totals")
                for field in ("empty_predictions", "healthy_alarms"):
                    if (
                        row["local_first"][group][field]
                        != row["majority_first"][group][field]
                    ):
                        raise ValueError(
                            "Changing priority altered which photos triggered"
                        )
            output[pair] = audit(base, row["local_first"])
    return output


def verify(reference, report):
    base = {}
    with reference.open() as stream:
        summary = json.loads(next(stream))
        for line in stream:
            name, key, *counts = line.split()
            rows = base.setdefault(name, {})
            if key in rows:
                raise ValueError("Duplicate reference image")
            rows[key] = list(map(int, counts))
    lines = list(map(json.loads, report.read_text().splitlines()))
    if (
        len(lines) != len(base)
        or set(dict(lines)) != set(base)
        or set(base) != set(summary["products"])
    ):
        raise ValueError("Incomplete product list")
    return {name: verify_runs(base[name], runs) for name, runs in lines}


if __name__ == "__main__":
    print(json.dumps(verify(*map(Path, sys.argv[1:])), allow_nan=False))
