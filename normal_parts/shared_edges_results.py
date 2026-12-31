"""Audit shared and leave-one-product-out edge classifiers on saved pixel counts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .shared_edges import POLICIES, WINDOWS, select
from .surface_coherence_results import surface_rows

METHODS = (*POLICIES, "agreement")


def validate(base, run):
    thresholds = np.asarray(run["limits"])
    if (
        thresholds.ndim != 3
        or thresholds.shape[0] != 2
        or not thresholds.shape[1]
        or thresholds.shape[2] != len(WINDOWS)
        or not np.isfinite(thresholds).all()
        or thresholds.min() < 0
    ):
        raise ValueError("Invalid calibration")
    if not run["images"].keys() <= base.keys():
        raise ValueError("Unknown image")
    for k, (t, options) in run["images"].items():
        if t != base[k][0] or not options:
            raise ValueError("Invalid reference area")
        seen = set()
        for i, j, v, pairs in options:
            if (
                type(i) is not int
                or type(j) is not int
                or not 0 <= i < thresholds.shape[1]
                or not 0 <= j < len(WINDOWS)
                or (i, j) in seen
                or not math.isfinite(v)
                or v <= thresholds[:, i, j].min()
            ):
                raise ValueError("Invalid proposal")
            seen.add((i, j))
            if len(pairs) != 2 or any(
                type(h) is not int
                or type(a) is not int
                or not 0 <= h <= min(t, a)
                or not 0 <= a <= 640**2
                for h, a in pairs
            ):
                raise ValueError("Invalid overlap")
            (h, a), (g, b) = pairs
            if not 0 <= g - h <= b - a:
                raise ValueError("Non-nested masks")
    return thresholds


def compare(base, record, seed, *, standalone=False):
    if record is None:
        return {
            k: (t, [[0, 0] if standalone else m[-1]] * (len(METHODS) + 1))
            for k, (t, m) in base.items()
        }
    if set(record) != {"42", "7"}:
        raise ValueError("Missing classifier seed")
    limits = {s: validate(base, run) for s, run in record.items()}
    if limits["42"].shape != limits["7"].shape:
        raise ValueError("Region set changed")
    rows = {}
    for k, (t, m) in base.items():
        prev = [0, 0] if standalone else m[-1]
        opts = [prev] * (len(METHODS) + 1)
        if not prev[1]:
            options = {s: r["images"].get(k, (0, []))[1] for s, r in record.items()}
            opts[1:] = [
                select(limits, options, seed, policy) or prev for policy in METHODS
            ]
        rows[k] = (t, opts)
    return rows


def shared_rows(truth, seed, records, *, standalone=False, replace=False):
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    if standalone:
        for p, items in truth.items():
            base = {k: (t, [[0, 0]]) for k, t in items.items()}
            yield p, compare(base, records[p], seed)
    else:
        for p, base in surface_rows(truth, seed):
            if replace:
                base = {k: (t, m[:1]) for k, (t, m) in base.items()}
            yield p, compare(base, records[p], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--exclude", action="store_true")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--standalone", action="store_true")
    mode_group.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    truth = annotations(args.roots)
    mode = "excluded" if args.exclude else "results"
    records = json.loads(Path(f"normal_parts_shared_edges_{mode}.json").read_text())
    for seed in (42, 7):
        result = summarize_rows(
            shared_rows(
                truth, seed, records, standalone=args.standalone, replace=args.replace
            ),
            METHODS,
        )
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
