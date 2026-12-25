"""Audit edge and faint-part comparisons against the previous scan."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .logical_scan_results import summarize

METHODS = ("prior", "edges", "faint", "joined", "broad", "full")


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    if any(not isfinite(run[k]) or run[k] < 0 for k in ("limits", "broad_limit")):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["resolved"]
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
        active, inactive = ("edges", "faint") if ref[2] else ("faint", "edges")
        if masks[inactive] != ref or masks["joined"] != masks[active]:
            raise ValueError(f"Inconsistent branch at {key}")
        if ref[2]:
            if masks["broad"] != masks["edges"] or masks["full"] != masks["edges"]:
                raise ValueError(f"Changed nonempty prediction at {key}")
        else:
            _, small_hits, small_area = masks["broad"]
            _, hits, area = masks["full"]
            if not 0 <= hits - small_hits <= area - small_area:
                raise ValueError(f"Invalid region expansion at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("gap_texture")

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
