"""Audit the contribution of normal object appearance after a spatial change."""

import argparse
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .patch_balance_results import read
from .spin_results import run as previous
from .verified_pair_results import validate

MODES = ("before", "shape", "q90", "q95", "q99", "max")


def compare(prior, record):
    limits = record["limits"]
    thresholds = np.asarray(limits["distance"])
    if (
        thresholds.shape != (4,)
        or not np.isfinite(thresholds).all()
        or thresholds.min() < 0
        or (np.diff(thresholds) < 0).any()
        or type(limits["area"]) is not int
        or limits["area"] < 0
    ):
        raise ValueError("Invalid normal calibration")
    if prior.keys() != record["images"].keys():
        raise ValueError("Different image set")
    rows = {name: prior.copy() for name in MODES}
    for key, (t, masks) in record["images"].items():
        validate(prior[key], t)
        if (
            set(masks) != set(MODES[1 : 1 + len(masks)])
            or len(set(map(tuple, masks.values()))) > 1
        ):
            raise ValueError("Inconsistent object thresholds")
        for mode, pair in masks.items():
            validate([t, *pair], prior[key][0])
            if not pair[1]:
                raise ValueError("Empty object")
            rows[mode][key] = [t, *pair]
    return rows


def run(root, live=None, *, return_rows=False):
    base = previous(root, root / "normal_parts_spin_live.json.xz", return_rows=True)
    record = read(root / "normal_parts_overhang_results.json.xz")
    checks = read(live) if live else None
    if live and checks.keys() != base.keys():
        raise ValueError("Different seeds")
    result = {}
    for seed, products in base.items():
        active = {p for p, (route, _) in products.items() if route == "material"}
        if len(active) != 1 or (live and checks[seed].keys() != active):
            raise ValueError("Unexpected material fits")
        result[seed] = {}
        pooled = {name: {} for name in MODES}
        for product, (route, prior) in products.items():
            variants = dict.fromkeys(MODES, prior)
            if product in active:
                variants = compare(prior, record)
                if live:
                    verify_live(checks[seed][product], route, variants["q95"])
            if return_rows:
                result[seed][product] = route, variants["q95"]
                continue
            result[seed][product] = {k: summarize(v) for k, v in variants.items()}
            for name, rows in variants.items():
                pooled[name].update(
                    {k.replace("/", f"/{product}/", 1): v for k, v in rows.items()}
                )
        if not return_rows:
            result[seed]["overall"] = {k: summarize(v) for k, v in pooled.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))
