"""Check the terminal completion comparison against every prior prediction."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize

METHODS = ("prior", "fragment", "ends")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    if len(run["limits"]) != 2 or any(
        type(v) is not int or v < 0 for v in run["limits"]
    ):
        raise ValueError("Invalid endpoint limits")
    for field in ("calibration", "span"):
        if run[field] != baseline[field]:
            raise ValueError(f"Different fitted {field}")
    for key, masks in rows.items():
        ref = initial[key]["loose"]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different previous scan at {key}")
        if ref[2] and masks["ends"] != masks["fragment"]:
            raise ValueError(f"Overwrote previous alarm at {key}")
        if not ref[2] and masks["fragment"] != ref:
            raise ValueError(f"Added fragment at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if (
                not all(type(n) is int for n in counts)
                or t != ref[0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts at {key}/{method}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("foreign_completion")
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
    for name, pairs in verify(json.loads(args.archive.read_text()), args.root).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
