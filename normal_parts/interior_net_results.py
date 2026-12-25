"""Compare normal interior measurements and synthetic blockage learning."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize


def audit(pair, base):
    if set(pair) != {"statistics", "network", "repeat"}:
        raise ValueError("Incomplete interior comparison")
    limits = pair["statistics"]["limits"]
    if (
        set(limits) != {"brightness", "spread", "texture"}
        or not all(math.isfinite(x) and x >= 0 for x in limits.values())
        or not math.isfinite(pair["network"]["limit"])
    ):
        raise ValueError("Invalid normal cutoff")
    prior = {key: m["full"] for key, m in base["images"].items()}
    summaries = {"prior": summarize(prior)}
    for name in ("statistics", "network"):
        run = pair[name]
        rows = run["images"]
        if rows.keys() != prior.keys():
            raise ValueError("Different image set")
        methods = (*limits, "joint") if name == "statistics" else ("neural",)
        for key, masks in rows.items():
            if set(masks) != set(methods):
                raise ValueError("Missing controls")
            for counts in masks.values():
                t, h, p = counts
                if (
                    not all(type(v) is int for v in counts)
                    or t != prior[key][0]
                    or not 0 <= h <= min(t, p)
                ):
                    raise ValueError(f"Invalid counts for {key}")
        for method in methods:
            proposed = {
                k: row[method] if row[method][2] else prior[k]
                for k, row in rows.items()
            }
            summaries[method] = summarize(proposed)
            summaries[method + "_guarded"] = summarize(
                {
                    k: prior[k] if base["images"][k]["logical"][2] else counts
                    for k, counts in proposed.items()
                }
            )
    summaries["agreement"] = summarize(combine(pair, prior))
    return summaries


def combine(pair, prior):
    repeat = pair["repeat"]
    if (
        repeat["limit"] != pair["network"]["limit"]
        or repeat["limits"] != pair["statistics"]["limits"]
    ):
        raise ValueError("Normal calibration changed")
    if repeat["images"].keys() != prior.keys():
        raise ValueError("Incomplete repeat")
    results = {}
    for key, masks in repeat["images"].items():
        a = pair["network"]["images"][key]["neural"]
        b = pair["statistics"]["images"][key]["joint"]
        if (
            set(masks) != {"neural", "joint", "intersection"}
            or masks["neural"] != a
            or masks["joint"] != b
        ):
            raise ValueError(f"Different repeat counts at {key}")
        counts = masks["intersection"]
        t, h, p = counts
        if not (
            all(type(v) is int for v in counts)
            and t == a[0]
            and max(0, a[1] + b[1] - t) <= h <= min(a[1], b[1])
            and 0 <= p - h <= min(a[2] - a[1], b[2] - b[1])
        ):
            raise ValueError(f"Invalid intersection at {key}")
        results[key] = counts if p else prior[key]
    return results


def verify(runs, root):
    base = json.loads((root / "normal_parts_mobile_context_results.json").read_text())
    if not runs or runs.keys() != base.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(pair, base[product][seed]) for seed, pair in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
