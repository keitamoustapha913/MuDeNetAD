"""Recompute the appearance inventory results from saved nonempty predictions."""

import json
import math
import sys
from pathlib import Path

from dense_region_audit import audit
from normal_parts.live_evaluate import score


def verify(base, report):
    if set(report["validation"]) != {"42", "7"} or set(report["results"]) != {
        "42",
        "7",
    }:
        raise ValueError("Missing or unexpected seed")
    expected = {
        f"{a}_{b}" for a in ("moving", "fixed") for b in ("mean", "conditional")
    }
    result = {}
    for seed, methods in report["results"].items():
        val = report["validation"][seed]
        if set(methods) != expected or set(val) != {"moving", "fixed"}:
            raise ValueError("Missing control")
        for errors in val.values():
            if set(errors) != {"mean", "conditional", "shuffled"} or any(
                not math.isfinite(x) or x < 0 for x in errors.values()
            ):
                raise ValueError("Invalid normal error")
        for row in methods.values():
            audit(base, row)
        result[seed] = {
            name: {
                group: row[group]["pooled"]
                for group in ("logical_anomalies", "structural_anomalies", "combined")
            }
            for name, row in methods.items()
        }
    return result


def check(reference, *files, verifier=verify):
    groups = {}
    lines = reference.read_text().splitlines()
    expected = json.loads(lines[0])["products"]
    for line in lines[1:]:
        product, key, *values = line.split()
        group = groups.setdefault(product, {})
        if key in group:
            raise ValueError("Duplicate reference")
        group[key] = list(map(int, values))
    if set(groups) != set(expected):
        raise ValueError("Incomplete reference")
    for product, rows in groups.items():
        if score(rows, "combined") != expected[product]["combined"]:
            raise ValueError("Changed reference")
    result = {}
    for file in files:
        reports = list(map(json.loads, file.read_text().splitlines()))
        if len(reports) != len(expected) or set(dict(reports)) != set(expected):
            raise ValueError("Incomplete or duplicate reports")
        result[str(file)] = {name: verifier(groups[name], run) for name, run in reports}
    return result


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), allow_nan=False))
