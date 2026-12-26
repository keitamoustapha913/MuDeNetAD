"""Measure whether a detached region has the usual thickness of a learned path."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .strand_results import run as verify
from .verified_pair_results import validate


def compare(prior, record):
    limits = record["limits"]
    if not 0 < limits["min"] <= limits["max"] or limits["area"] < 0:
        raise ValueError("Invalid normal span")
    if record["images"].keys() != prior.keys():
        raise ValueError("Image set changed")
    rows = {"before": prior, "area": prior.copy(), "matched": prior.copy()}
    for key, (t, masks) in record["images"].items():
        validate(prior[key], t)
        if masks.keys() - {"area", "matched"}:
            raise ValueError("Unexpected fragment")
        for mode, (h, p) in masks.items():
            validate([t, h, p], prior[key][0])
            if not limits["area"] < p <= record["pixels"]:
                raise ValueError("Invalid fragment size")
            rows[mode][key] = [t, h, p]
        if "matched" in masks:
            a, b = masks.get("area", [0, 0])
            h, p = masks["matched"]
            if not 0 <= a - h <= b - p:
                raise ValueError("Matched pixels outside area proposal")
    return {k: summarize(v) for k, v in rows.items()}


if __name__ == "__main__":
    live = Path("normal_parts_strand_live.json.xz")
    verify(Path("."), live)
    record = read(Path("normal_parts_loose_strand.json.xz"))
    print(
        json.dumps(
            {
                s: {p: compare(r["images"], record) for p, r in products.items()}
                for s, products in read(live).items()
            },
            allow_nan=False,
        )
    )
