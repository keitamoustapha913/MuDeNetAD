"""Recount residual object controls after scaled motif recovery."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .scaled_motif_results import audit as audit_scaled
from .surface_context_check import expected
from .weak_texture_results import select

LEVELS = ("median", "upper")
METHODS = {
    q + "_" + m + s
    for q in LEVELS
    for m in ("area", "extent", "joint")
    for s in ("", "_expanded")
}


def bounded(rows, base, *, expanded=True):
    name = "upper_area_expanded" if expanded else "upper_area"
    return {
        key: masks[name]
        if not base[key][2] and not masks["upper_extent"][2] and masks[name][2]
        else base[key]
        for key, masks in rows.items()
    }


def audit(run, base):
    limits = run["limits"]
    if limits.keys() != {
        q + "_" + k for q in LEVELS for k in ("area", "extent")
    } or not all(math.isfinite(v) and v >= 0 for v in limits.values()):
        raise ValueError("Invalid normal calibration")
    rows = run["images"]
    if rows.keys() != base.keys():
        raise ValueError("Different image set")
    for key, masks in rows.items():
        if masks.keys() != METHODS:
            raise ValueError("Missing controls")
        for counts in masks.values():
            t, h, p = counts
            if (
                not all(type(v) is int for v in counts)
                or t != base[key][0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts for {key}")
        for q in LEVELS:
            for suffix in ("", "_expanded"):
                a, e, j = (
                    masks[q + "_" + m + suffix] for m in ("area", "extent", "joint")
                )
                if bool(j[2]) != bool(a[2] and e[2]) or (j[2] and not a == e == j):
                    raise ValueError("Invalid joint decision")
            for m in ("area", "extent", "joint"):
                name = q + "_" + m
                _, h, p = masks[name]
                _, u, v = masks[name + "_expanded"]
                if bool(p) != bool(v) or u < h or v - u < p - h:
                    raise ValueError("Invalid mask expansion")
    report = {"prior": summarize(base)}
    for name in sorted(METHODS):
        for fallback in (True, False):
            label = name + ("_fallback" if fallback else "_priority")
            report[label] = summarize(select(rows, base, (name,), fallback))
    report["bounded"] = summarize(bounded(rows, base, expanded=False))
    report["bounded_expanded"] = summarize(bounded(rows, base))
    return report


def verify(runs, root):
    prior = expected(root)
    scaled = json.loads((root / "normal_parts_scaled_motif_results.json").read_text())
    if not runs or runs.keys() != scaled.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if (
            pairs.keys() != prior[product].keys()
            or pairs.keys() != scaled[product].keys()
        ):
            raise ValueError("Different seeds")
        reports[product] = {}
        for seed, run in pairs.items():
            previous = prior[product][seed]
            small = scaled[product][seed]
            audit_scaled(small, previous)
            base = select(small["images"], previous, ("both",))
            reports[product][seed] = audit(run, base)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
