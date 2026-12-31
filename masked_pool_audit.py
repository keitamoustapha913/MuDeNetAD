"""Recompute standalone localization from all nonempty masked pooling records."""

import json
import math
import sys
from pathlib import Path

from dense_region_audit import audit
from normal_parts.live_evaluate import score


def verify(base, report):
    validation = report["validation"]
    runs = report["results"]
    if set(validation) != {"42", "7", "random"} or set(runs) != set(validation) | {
        "mean"
    }:
        raise ValueError("Incomplete controls")
    sizes = set()
    for trial in validation.values():
        sizes.add(sum(trial["areas"]))
        if (
            len(trial["areas"]) != 8
            or min(trial["areas"]) < 0
            or any(
                not math.isfinite(trial[key]) or trial[key] < 0
                for key in ["mean_mse", "normal_mse", "shuffled_mse"]
            )
        ):
            raise ValueError("Invalid validation summary")
    if len(sizes) != 1 or min(sizes) <= 0:
        raise ValueError("Grid sizes disagree")
    for run in runs.values():
        if set(run) != {"dense", "group", "union"}:
            raise ValueError("Incomplete localization variants")
        for record in run.values():
            audit(base, record)
        for method in ["dense", "group"]:
            for key, (_, hits, area) in run[method]["alerts"].items():
                union = run["union"]["alerts"].get(key)
                if union is None or union[1] < hits or union[2] < area:
                    raise ValueError("Union lost predicted pixels")
    return len(base)


def check(reference, results):
    groups = {}
    lines = reference.read_text().splitlines()
    expected = json.loads(lines[0])["products"]
    for line in lines[1:]:
        product, key, *values = line.split()
        group = groups.setdefault(product, {})
        if key in group:
            raise ValueError("Duplicate reference")
        group[key] = list(map(int, values))
    for product, rows in groups.items():
        if score(rows, "combined") != expected[product]["combined"]:
            raise ValueError("Changed reference")
    reports = list(map(json.loads, results.read_text().splitlines()))
    if (
        len(reports) != len(expected)
        or set(dict(reports)) != set(expected)
        or set(expected) != set(groups)
    ):
        raise ValueError("Incomplete or duplicate reports")
    return {name: verify(groups[name], run) for name, run in reports}


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:]))))
