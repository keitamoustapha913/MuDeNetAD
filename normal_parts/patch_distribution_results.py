"""Recount replacement and expansion controls for rare local patches."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_distribution import choose_area, select


def audit(pair, prior, seed):
    if set(pair) != {"9", "21"}:
        raise ValueError("Incomplete scale comparison")
    base = {k: v["full"] for k, v in prior["images"].items()}
    reports = {"base": summarize(base)}
    for width, run in pair.items():
        rows = run["images"]
        limit = run["limit"]
        if run["seed"] != int(seed) or run["width"] != int(width):
            raise ValueError("Wrong training control")
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid normal cutoff")
        if rows.keys() != base.keys():
            raise ValueError("Different image set")
        for key, row in rows.items():
            if (
                set(row) != {"peak", "wide", "tight"}
                or not math.isfinite(row["peak"])
                or row["peak"] < 0
            ):
                raise ValueError("Invalid local evidence")
            for name in ("wide", "tight"):
                t, h, p = row[name]
                if (
                    not all(type(v) is int for v in row[name])
                    or t != base[key][0]
                    or not 0 <= h <= min(t, p)
                    or (p and row["peak"] <= limit)
                ):
                    raise ValueError(f"Invalid counts for {key}")
        for method in ("wide", "tight"):
            for rule in ("fallback", "first", "expand", "fragment"):
                results = {
                    key: rows[key][method]
                    if choose_area(
                        before[2], rows[key][method][2], rows[key]["peak"], limit, rule
                    )
                    else before
                    for key, before in base.items()
                }
                reports[f"{width}_{method}_{rule}"] = summarize(results)
    reports["paired"] = summarize(paired_counts(pair, base))
    return reports


def paired_counts(pair, base):
    """Select whole masks using only prediction sizes and the two peaks."""
    chosen = {}
    for key, before in base.items():
        small, large = (pair[w]["images"][key] for w in ("9", "21"))
        sizes = [
            {"peak": row["peak"], "wide": row["wide"][2], "tight": row["tight"][2]}
            for row in (small, large)
        ]
        decision = select(before[2], *sizes, (pair["9"]["limit"], pair["21"]["limit"]))
        chosen[key] = {
            "prior": before,
            "small_wide": small["wide"],
            "large_wide": large["wide"],
            "large_tight": large["tight"],
        }[decision]
    return chosen


def verify(runs, root):
    prior = json.loads(
        (root / "normal_parts_mobile_completion_results.json").read_text()
    )
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != prior[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(pair, prior[product][seed], seed)
            for seed, pair in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
