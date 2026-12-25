"""Audit direct and restricted uses of normal-scale and enlarged extra motifs."""

import argparse
import json
import math
from pathlib import Path

from .endpoint_context_results import previous, resolved
from .endpoint_context_results import verify as verify_endpoints
from .logical_scan_results import summarize
from .motif_surplus import prefer_fixed


def references(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = previous(root)
    ends = load("endpoint_context")
    verify_endpoints(ends, root)
    logic = load("logical_scan")
    return {
        product: {
            seed: (
                resolved(
                    ends[product][seed]["images"], rows, logic[product][seed]["images"]
                ),
                logic[product][seed]["images"],
            )
            for seed, rows in pairs.items()
        }
        for product, pairs in base.items()
    }


def narrow(rows, base, logic):
    return {
        k: row["fixed"]
        if prefer_fixed(base[k][2], logic[k][2], row["fixed"][2])
        else base[k]
        for k, row in rows.items()
    }


def audit(run, base, logic):
    rows = run["images"]
    if not base or rows.keys() != base.keys():
        raise ValueError("Different image set")
    if (
        set(run["limits"]) != {"fixed", "larger"}
        or not all(0 <= v <= 1 for v in run["limits"].values())
        or not math.isfinite(run["distance"])
        or run["distance"] < 0
    ):
        raise ValueError("Invalid normal calibration")
    methods = ("fixed", "larger", "verified")
    for key, masks in rows.items():
        if set(masks) != set(methods):
            raise ValueError("Incomplete controls")
        for counts in masks.values():
            t, h, p = counts
            if (
                not all(type(v) is int for v in counts)
                or t != base[key][0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts for {key}")
        if masks["verified"][2] and masks["verified"] not in (
            masks["fixed"],
            masks["larger"],
        ):
            raise ValueError("Inconsistent motif selection")
    reports = {"prior": summarize(base)}
    for method in methods:
        reports[method] = summarize(
            {k: row[method] if row[method][2] else base[k] for k, row in rows.items()}
        )
    reports["narrow"] = summarize(narrow(rows, base, logic))
    return reports


def verify(runs, root):
    base = references(root)
    if runs.keys() != base.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(run, *base[product][seed]) for seed, run in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
