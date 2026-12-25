"""Audit learned material contact and inventory confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = ("prior", "expected", "visible", "confirmed", "joined", "guarded")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    limits = np.asarray(run["limits"])
    pairs = np.asarray(run["pairs"])
    spread = np.asarray(run["spread"])
    if (
        limits.ndim != 2
        or limits.shape[0] != limits.shape[1]
        or spread.shape != limits.shape
        or not np.isfinite(spread).all()
        or (spread < 0).any()
        or not np.allclose(spread, spread.T)
        or pairs.shape != limits.shape
        or pairs.dtype != bool
        or np.tril(pairs).any()
        or not np.isfinite(limits).all()
        or (limits < 0).any()
        or not np.allclose(limits, limits.T)
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]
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
        for smaller, larger in [
            ("prior", "expected"),
            ("expected", "visible"),
            ("confirmed", "prior"),
            ("confirmed", "guarded"),
            ("guarded", "joined"),
            ("joined", "visible"),
        ]:
            _, a, b = masks[smaller]
            _, c, d = masks[larger]
            if not 0 <= c - a <= d - b:
                raise ValueError(f"Invalid expansion at {key}/{larger}")
        if masks["prior"] == masks["confirmed"] and masks["visible"] != masks["joined"]:
            raise ValueError(f"Inconsistent joined counts at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = {
        k: v
        for k, v in load("logical_scan").items()
        if all(r["route"] == "regions" for r in v.values())
    }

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
