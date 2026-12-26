"""Measure the benefit and false-alarm cost of acting on unusual local patches."""

import json
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def compare(prior, stage, *, return_rows=False):
    if stage["images"].keys() != prior.keys():
        raise ValueError("Incomplete memory comparison")
    limits = stage["limits"]
    thresholds = np.asarray([limits["0.95"], limits["1.0"]])
    if (
        thresholds.shape != (2, 3)
        or not np.isfinite(thresholds).all()
        or thresholds.min() < 0
        or (thresholds[0] > thresholds[1]).any()
    ):
        raise ValueError("Invalid normal calibration")
    variants = {
        f"{q}_{w}_{f}": prior.copy()
        for q in ("0.95", "1.0")
        for w in (1, 3, 7)
        for f in (0.25, 0.5)
    }
    for k, (truth, maps) in stage["images"].items():
        validate(prior[k], truth)
        for name, (h, p) in maps.items():
            validate([truth, h, p], prior[k][0])
            if name not in variants or not p:
                raise ValueError("Invalid memory control")
            if not prior[k][2]:
                variants[name][k] = [truth, h, p]
    if return_rows:
        return {"before": prior, **variants}
    return {
        name: summarize(rows) for name, rows in {"before": prior, **variants}.items()
    }


def run(root):
    base = read(root / "normal_parts_overhang_live.json.xz")
    records = read(root / "normal_parts_interior_memory_results.json.xz")
    if records.keys() != base.keys():
        raise ValueError("Different seeds")
    result = {}
    for s, products in base.items():
        if records[s].keys() != {"open", "restricted", "common", "median"}:
            raise ValueError("Missing position control")
        prior = products["breakfast_box"]["images"]
        result[s] = {key: compare(prior, v) for key, v in records[s].items()}
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(".")), allow_nan=False))
