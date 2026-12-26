"""Audit conditional local appearance against the integrated inspector."""

import json
import math
import sys
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

METHODS = ("expected", "closer", "both", "unexplained")
REST = ("expected", "rest", "preferred", "compact", "isolated")


def compare(prior, record):
    if not record["limits"] or not all(
        math.isfinite(v) and v > 0 for v in record["limits"].values()
    ):
        raise ValueError("Invalid normal limits")
    if prior.keys() != record["images"].keys():
        raise ValueError("Incomplete context evaluation")
    methods = REST if "scene" in record["limits"] else METHODS
    keys = tuple(f"{k}_{f}" for k in methods for f in (0.5, 1.0))
    rows = {
        prefix + k: prior.copy() for prefix in ("fallback_", "narrow_") for k in keys
    }
    rows["before"] = prior
    for image, (truth, proposals) in record["images"].items():
        validate(prior[image], truth)
        for key, pair in proposals.items():
            validate([truth, *pair], truth)
            if key not in keys or pair[1] == 0:
                raise ValueError("Invalid local mask")
            if not prior[image][2]:
                rows["fallback_" + key][image] = [truth, *pair]
            elif pair[1] < prior[image][2]:
                rows["narrow_" + key][image] = [truth, *pair]
        for method in methods:
            low = method + "_0.5"
            high = method + "_1.0"
            if (low in proposals) != (high in proposals):
                raise ValueError("Missing linked threshold")
            for inner, outer in (
                (high, low),
                (low, "expected_0.5"),
                (high, "expected_1.0"),
            ):
                h, p = proposals.get(inner, [0, 0])
                a, b = proposals.get(outer, [0, 0])
                if not 0 <= a - h <= b - p:
                    raise ValueError("Non-nested masks")
    return rows


def run(root, archive):
    base = read(root / "normal_parts_component_live.json.xz")
    records = {} if archive.is_dir() else read(archive)
    results = {}
    for s, products in base.items():
        results[s] = {}
        for p, row in products.items():
            if row["route"] != "context":
                continue
            if archive.is_dir():
                records.setdefault(s, {})[p] = read(archive / f"{p}-{s}.json.xz")
            variants = compare(row["images"], records[s][p])
            results[s][p] = {k: summarize(v) for k, v in variants.items()}
    if records.keys() != results.keys() or any(
        v.keys() != results[s].keys() for s, v in records.items()
    ):
        raise ValueError("Unexpected product or seed")
    return records if archive.is_dir() else results


if __name__ == "__main__":
    archive = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "normal_parts_context_neighbors_results.json.xz"
    )
    print(json.dumps(run(Path("."), archive), separators=(",", ":"), allow_nan=False))
