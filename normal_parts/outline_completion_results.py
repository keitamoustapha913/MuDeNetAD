"""Verify every logical baseline and report paired results after outline completion."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize

METHODS = ("base", "fixed", "learned", "guarded")


def audit(run, baseline):
    rows = run["images"]
    if rows.keys() != baseline.keys():
        raise ValueError("Different image set")
    for key, masks in rows.items():
        if masks.keys() != set(METHODS) or masks["base"] != baseline[key]:
            raise ValueError(f"Different baseline or methods at {key}")
        truth, hit, predicted = baseline[key]
        for name, (t, h, p) in masks.items():
            if t != truth or h > min(p, t) or not 0 <= h - hit <= p - predicted:
                raise ValueError(f"Impossible union at {key}/{name}")
        _, h, p = masks["guarded"]
        _, h2, p2 = masks["learned"]
        if not 0 <= h2 - h <= p2 - p:
            raise ValueError(f"Guard enlarged an alert at {key}")
    return {m: summarize({k: v[m] for k, v in rows.items()}) for m in METHODS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--baseline", type=Path, default=Path("normal_parts_logical_scan_results.json")
    )
    args = parser.parse_args()
    prior = json.loads(args.baseline.read_text())
    for name, runs in json.loads(args.archive.read_text()).items():
        if runs.keys() != prior[name].keys():
            raise ValueError("Incomplete seed comparison")
        for seed, run in runs.items():
            for method, metrics in audit(run, prior[name][seed]["images"]).items():
                print(name, seed, method, metrics)
