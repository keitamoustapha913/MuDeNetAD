"""Check the path appearance comparison against every prior prediction."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = (
    "prior",
    "texture",
    "whole",
    "fill",
    "local",
    "sustained",
    "relaxed",
    "supported",
    "guarded",
    "continuous",
)


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    distances = np.asarray(run["distances"])
    limits = np.asarray(run["limits"])
    if (
        distances.shape != (2,)
        or not np.isfinite(distances).all()
        or not 0 < distances[0] <= distances[1]
        or not np.isfinite(run["width"])
        or run["width"] <= 0
        or limits.shape != (3,)
        or not np.isfinite(limits).all()
        or (limits < 0).any()
        or limits[1] > 1
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["local"]
        if masks.keys() != set(METHODS) or masks["prior"] != ref:
            raise ValueError(f"Different previous scan at {key}")
        for method, counts in masks.items():
            t, h, p = counts
            if (
                not all(type(n) is int for n in counts)
                or t != ref[0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts at {key}/{method}")
        whole, local = masks["whole"], masks["local"]
        if whole != ref and any(
            masks[m] != whole for m in ("fill", "local", "sustained")
        ):
            raise ValueError(f"Inconsistent global prediction at {key}")
        if masks["fill"] != (whole if ref[2] else local):
            raise ValueError(f"Inconsistent fallback at {key}")
        if masks["sustained"] not in (whole, local):
            raise ValueError(f"Unknown local prediction at {key}")
        if masks["supported"] not in (ref, masks["relaxed"]) or masks[
            "guarded"
        ] not in (ref, masks["supported"]):
            raise ValueError(f"Unknown guarded prediction at {key}")
        expected = (
            masks["supported"]
            if masks["supported"] == whole and whole != ref
            else masks["guarded"]
        )
        if masks["continuous"] != expected:
            raise ValueError(f"Inconsistent continuous prediction at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    prior = json.loads((root / "normal_parts_surface_scan_results.json").read_text())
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
