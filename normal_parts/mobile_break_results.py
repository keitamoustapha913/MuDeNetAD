"""Audit partial-component reviews and recount all previous mobile decisions."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

from .mobile_break import METHODS
from .mobile_counts_results import report as baseline
from .multi_vacancy_results import annotations


def delta(current, prior):
    controls = deepcopy(current)
    changes = {p: row.pop("breaks") for p, row in controls.items() if "breaks" in row}
    if json.loads(json.dumps(controls, allow_nan=False)) != prior:
        raise ValueError("Inventory controls changed")
    if changes.keys() != {p for p, row in prior.items() if "fit" in row}:
        raise ValueError("Eligibility changed")
    for p, review in changes.items():
        limit = review["limit"]
        if not math.isfinite(limit):
            raise ValueError("Invalid normal cutoff")
        for key, (score, options) in review["changes"].items():
            if not math.isfinite(score) or score <= limit:
                raise ValueError("Invalid break score")
            t, (total, typed, guarded) = prior[p]["images"][key]
            if not typed[1] or total != typed or guarded[1]:
                raise ValueError("Not a shortage warning")
            if len(options) != len(METHODS) or any(
                not 0 <= h <= min(area, t) for h, area in options
            ):
                raise ValueError("Invalid mask counts")
            (_, area), (h, a), (u, b) = options
            if not area or h > u or a - h > b - u:
                raise ValueError("Inconsistent thresholds")
    return changes


def report(truth, seed, changes):
    prior = json.loads(Path("normal_parts_mobile_counts_results.json").read_text())[
        str(seed)
    ]
    current = deepcopy(prior)
    for p, row in changes.items():
        current[p]["breaks"] = row
    delta(current, prior)
    results = {}
    for i, name in enumerate(("typed", *METHODS)):
        data = deepcopy(prior)
        if i:
            for p, row in changes.items():
                for key, (_, options) in row["changes"].items():
                    data[p]["images"][key][1][1] = options[i - 1]
        for p, groups in baseline(truth, seed, data).items():
            results.setdefault(p, {})[name] = {
                g: row["typed"] for g, row in groups.items()
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_break_results.json").read_text())
    for seed, rows in archive.items():
        print(seed, json.dumps(report(truth, seed, rows), indent=2))
