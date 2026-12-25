"""Check the per-image baseline and exact bounds on unions of predicted masks."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize


def audit(run, previous):
    rows = run["images"]
    baseline = previous["images"]
    if rows.keys() != baseline.keys() or not rows:
        raise ValueError("Different test set")
    methods = {"prior", "scale", "union"}
    for key, masks in rows.items():
        if masks.keys() != methods or masks["prior"] != baseline[key]["both"]:
            raise ValueError(f"Different baseline or methods at {key}")
        truth = masks["prior"][0]
        for t, h, p in masks.values():
            if t != truth or not 0 <= h <= min(p, t):
                raise ValueError(f"Invalid counts at {key}")
        for values in (
            {m: h for m, (_, h, p) in masks.items()},
            {m: p - h for m, (_, h, p) in masks.items()},
        ):
            a, b, c = (values[m] for m in ("prior", "scale", "union"))
            if not max(a, b) <= c <= a + b:
                raise ValueError(f"Impossible union at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in sorted(methods)}


def verify(runs, prior):
    if runs.keys() != prior.keys() or not runs:
        raise ValueError("Different set of seeds")
    return {seed: audit(run, prior[seed]) for seed, run in runs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--baseline", type=Path, default=Path("normal_parts_mobile_repair_results.json")
    )
    args = parser.parse_args()
    prior = json.loads(args.baseline.read_text())
    runs = json.loads(args.archive.read_text())
    if runs.keys() != prior.keys():
        raise ValueError("Different products")
    for name, pairs in runs.items():
        for seed, report in verify(pairs, prior[name]).items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
