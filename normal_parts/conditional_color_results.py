"""Recount conditional color alternatives using independent full-image controls."""

import argparse
import json
import math
from pathlib import Path

from .component_context_check import expected
from .conditional_color import comparable
from .logical_scan_results import summarize


def choose(rows, base, name="neural_supported", guard=True):
    return {
        k: v[name]
        if v[name][2] and (not guard or comparable(base[k][2], v[name][2]))
        else base[k]
        for k, v in rows.items()
    }


def audit(run, base):
    rows = run["images"]
    if not base or rows.keys() != base.keys():
        raise ValueError("Different image set")
    limits = run["limits"]
    if set(limits) != {"direct", "neural"}:
        raise ValueError("Missing brightness control")
    for item in limits.values():
        if (
            set(item) != {"peak", "wide", "tight"}
            or not all(math.isfinite(x) and x >= 0 for x in item.values())
            or item["tight"] < item["wide"]
        ):
            raise ValueError("Invalid normal calibration")
    methods = {
        m + "_" + k
        for m in limits
        for k in ("wide", "tight", "direction", "supported", "relative")
    }
    for key, masks in rows.items():
        if masks.keys() != methods:
            raise ValueError("Incomplete controls")
        for counts in masks.values():
            t, h, p = counts
            if (
                not all(type(v) is int for v in counts)
                or t != base[key][0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts for {key}")
        for m in limits:
            for a, b in [
                ("wide", "direction"),
                ("direction", "supported"),
                ("supported", "relative"),
                ("wide", "tight"),
            ]:
                _, h, p = masks[m + "_" + a]
                _, u, v = masks[m + "_" + b]
                if u > h or v - u > p - h:
                    raise ValueError("Inconsistent region nesting")
    reports = {"prior": summarize(base)}
    for method in sorted(methods):
        reports[method] = summarize(choose(rows, base, method, False))
        reports[method + "_guarded"] = summarize(choose(rows, base, method))
    return reports


def verify(runs, root):
    base = expected(root)
    mobile = json.loads((root / "normal_parts_mobile_context_results.json").read_text())
    if not runs or runs.keys() != mobile.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(run, base[product][seed]) for seed, run in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
