"""Audit the repeated outline fit and incremental color masks."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .outline_completion_results import audit as audit_outline

METHODS = ("base", "guarded", "color", "uniform", "both")


def audit(run, previous, baseline):
    audit_outline(previous, baseline)
    rows = run["images"]
    if rows.keys() != baseline.keys():
        raise ValueError("Incomplete test set")
    for key, masks in rows.items():
        if masks.keys() != set(METHODS) or any(
            masks[m] != previous["images"][key][m] for m in ("base", "guarded")
        ):
            raise ValueError(f"Different repeated counts at {key}")
        for a, b in (
            ("base", "color"),
            ("guarded", "uniform"),
            ("guarded", "both"),
            ("color", "both"),
        ):
            t, h, p = masks[a]
            u, i, q = masks[b]
            if t != u or i > min(u, q) or not 0 <= i - h <= q - p:
                raise ValueError(f"Invalid union at {key}/{b}")
        for values in (
            {m: h for m, (_, h, p) in masks.items()},
            {m: p - h for m, (_, h, p) in masks.items()},
        ):
            if values["both"] - values["guarded"] > values["color"] - values["base"]:
                raise ValueError(f"Combined support exceeds its sources at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    prior = json.loads(
        (args.root / "normal_parts_outline_completion_results.json").read_text()
    )
    baseline = json.loads(
        (args.root / "normal_parts_logical_scan_results.json").read_text()
    )
    runs = json.loads(args.archive.read_text())
    if runs.keys() != prior.keys():
        raise ValueError("Different product set")
    for name, pairs in runs.items():
        if pairs.keys() != baseline[name].keys():
            raise ValueError("Different seed set")
        for seed, run in pairs.items():
            for method, metrics in audit(
                run, prior[name][seed], baseline[name][seed]["images"]
            ).items():
                print(name, seed, method, metrics)
