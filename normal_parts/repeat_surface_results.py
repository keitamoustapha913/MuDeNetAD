"""Check the repeated component comparison against every prior prediction."""

import argparse
import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize

METHODS = (
    "prior",
    "cell",
    "full",
    "strong",
    "partial",
    "restored",
    "seam",
    "edge",
    "paired",
)


def audit(run, baseline):
    rows = run["images"]
    initial = baseline["images"]
    if not rows or rows.keys() != initial.keys():
        raise ValueError("Different image set")
    limits = np.asarray(run["limits"])
    layout = run["layout"]
    if (
        len(run["gaps"]) != 4
        or any(type(v) is not int or v < 0 for v in run["gaps"])
        or any(
            len(pair) != 2
            or any(str(n) not in layout["heights"] or not 0 <= i < n for n, i in pair)
            for pair in run["pairs"]
        )
        or layout["pitch"] < 4
        or not layout["left"] < layout["split"] < layout["right"]
        or not layout["heights"]
        or any(
            int(n) < 1 or not np.isfinite(h) or h <= 0
            for n, h in layout["heights"].items()
        )
        or limits.shape != (2,)
        or not np.isfinite(limits).all()
        or (limits <= 0).any()
    ):
        raise ValueError("Invalid normal calibration")
    for key, masks in rows.items():
        ref = initial[key]["filled"]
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
        strong = masks["strong"]
        if strong != ref and (not ref[2] or masks["partial"] != strong):
            raise ValueError(f"Unconfirmed replacement at {key}")
        if masks["restored"] != (strong if ref[2] else masks["partial"]):
            raise ValueError(f"Invalid restoration at {key}")
        if masks["seam"] not in (masks["restored"], masks["full"]):
            raise ValueError(f"Unknown seam prediction at {key}")
        if masks["paired"] != masks["edge"] and (
            masks["edge"] != ref or masks["paired"][2]
        ):
            raise ValueError(f"Invalid confirmation at {key}")
        if any(masks[m] != ref and not masks[m][2] for m in METHODS if m != "paired"):
            raise ValueError(f"Empty replacement at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


def verify(runs, root):
    prior = json.loads((root / "normal_parts_path_backdrop_results.json").read_text())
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
