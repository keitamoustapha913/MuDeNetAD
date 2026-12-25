"""Recount endpoint alternatives over independent two-scale patch predictions."""

import argparse
import json
import math
from pathlib import Path

from .endpoint_context import use_endpoint
from .logical_scan_results import summarize
from .patch_distribution_results import paired_counts
from .patch_distribution_results import verify as verify_patches


def previous(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("mobile_completion")
    pair = load("patch_distribution")
    verify_patches(pair, root)
    return {
        product: {
            seed: paired_counts(
                pair[product][seed], {k: v["full"] for k, v in run["images"].items()}
            )
            for seed, run in pairs.items()
        }
        for product, pairs in base.items()
    }


def resolved(rows, base, logic):
    if rows.keys() != base.keys() or logic.keys() != base.keys():
        raise ValueError("Different image set")
    return {
        k: row["context"]
        if use_endpoint(base[k][2], logic[k][2], row["confident"][2])
        else base[k]
        for k, row in rows.items()
    }


def audit(run, base, logic):
    rows = run["images"]
    if not base or rows.keys() != base.keys():
        raise ValueError("Different image set")
    if (
        not all(math.isfinite(run[k]) for k in ("minimum", "typical", "offset"))
        or not -1 <= run["typical"] <= 1
    ):
        raise ValueError("Invalid normal calibration")
    methods = ("width", "template", "context", "confident")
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
        if masks["context"] not in (masks["width"], masks["template"]) or (
            masks["confident"][2] and masks["confident"] != masks["context"]
        ):
            raise ValueError("Inconsistent endpoint selection")
    reports = {"prior": summarize(base)}
    for method in methods:
        reports[method] = summarize(
            {k: row[method] if row[method][2] else base[k] for k, row in rows.items()}
        )
    reports["guarded"] = summarize(
        {
            k: row["context"] if row["confident"][2] or not base[k][2] else base[k]
            for k, row in rows.items()
        }
    )
    reports["resolved"] = summarize(resolved(rows, base, logic))
    return reports


def verify(runs, root):
    base = previous(root)
    logic = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    if runs.keys() != base.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(run, base[product][seed], logic[product][seed]["images"])
            for seed, run in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
