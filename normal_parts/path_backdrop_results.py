"""Check the unexplained material comparison against every prior prediction."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = (
    "prior",
    "visible",
    "compatible",
    "foreign",
    "trimmed",
    "joined",
    "retained",
    "filled",
)


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    limits = np.asarray(run["limits"])
    if (
        type(run["area"]) is not int
        or run["area"] < 0
        or limits.shape != (2,)
        or not np.isfinite(limits).all()
        or (limits < 0).any()
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["continuous"]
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
        empty = [ref[0], 0, 0]
        if masks["visible"] not in (ref, empty) or masks["compatible"] not in (
            masks["visible"],
            empty,
        ):
            raise ValueError(f"Invalid confirmation at {key}")
        raw, trim = masks["foreign"], masks["trimmed"]
        if not 0 <= raw[1] - trim[1] <= raw[2] - trim[2]:
            raise ValueError(f"Invalid trimming at {key}")
        if raw != ref and (
            raw[2] <= run["area"] or not trim[2] or masks["joined"] != trim
        ):
            raise ValueError(f"Invalid foreground replacement at {key}")
        if raw == ref and masks["joined"] not in (masks["compatible"], trim):
            raise ValueError(f"Unknown final prediction at {key}")
        expected = raw if raw != ref else masks["visible"]
        if masks["retained"] != expected:
            raise ValueError(f"Lost visible support decision at {key}")
        _, h, p = masks["filled"]
        if not 0 <= h - expected[1] <= p - expected[2] or (
            raw == ref and masks["filled"] != expected
        ):
            raise ValueError(f"Invalid filled contour at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    prior = json.loads((root / "normal_parts_path_scan_results.json").read_text())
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
