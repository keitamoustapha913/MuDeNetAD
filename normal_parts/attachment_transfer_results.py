"""Measure attachment predictions on silent and conflicting prior scans."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    if not math.isfinite(run["limit"]):
        raise ValueError("Invalid landmark limit")
    methods = {"all", "excluded"}
    if run["calibration"].keys() != methods:
        raise ValueError("Different training controls")
    for model in run["calibration"].values():
        if (
            not 0.75 <= model["agreement"] <= 1
            or model["direction"] not in (-1, 1)
            or len(model["size"]) != 2
            or not all(math.isfinite(x) and x > 0 for x in model["size"])
        ):
            raise ValueError("Invalid learned attachment")
    prior = {key: v["full"] for key, v in initial.items()}
    for key, masks in rows.items():
        if masks.keys() != methods:
            raise ValueError("Missing contrast control")
        for counts in masks.values():
            t, h, p = counts
            if (
                not all(type(v) is int for v in counts)
                or t != prior[key][0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts at {key}")
    summaries = {"prior": summarize(prior)}
    for method in sorted(methods):
        candidate = {k: v[method] for k, v in rows.items()}
        summaries[method] = summarize(
            {k: prior[k] if prior[k][2] else v for k, v in candidate.items()}
        )
        summaries[method + "_preferred"] = summarize(
            {k: v if v[2] else prior[k] for k, v in candidate.items()}
        )
    return summaries


def verify(runs, root):
    prior = json.loads((root / "normal_parts_part_contrast_results.json").read_text())
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
    reports = {}
    for name, pairs in runs.items():
        if pairs.keys() != prior[name].keys():
            raise ValueError("Different seeds")
        reports[name] = {s: audit(run, prior[name][s]) for s, run in pairs.items()}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
