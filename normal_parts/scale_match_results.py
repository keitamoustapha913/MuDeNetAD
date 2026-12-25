"""Recount proposal selection after a fresh fit of the complete scale scan."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .scale_transfer_results import verify as verify_scale


def verify(runs, previous, baseline):
    verify_scale(previous, baseline)
    if runs.keys() != previous.keys():
        raise ValueError("Different seed set")
    reports = {}
    methods = ("union", "selected", "guarded", "extended")
    for seed, run in runs.items():
        rows = run["images"]
        initial = previous[seed]["images"]
        if rows.keys() != initial.keys():
            raise ValueError("Different image set")
        for key, row in rows.items():
            ref = initial[key]
            if row.keys() != set(methods) or row["union"] != ref["union"]:
                raise ValueError(f"Different scale scan at {key}")
            t, h, p = ref["prior"]
            for u, i, q in row.values():
                if u != t or i > min(t, q) or not 0 <= i - h <= q - p:
                    raise ValueError(f"Invalid extension at {key}")
            _, a, b = row["guarded"]
            for method in ("selected", "extended"):
                _, i, q = row[method]
                if not 0 <= i - a <= q - b:
                    raise ValueError(f"Missing guarded pixels at {key}")
        reports[seed] = {
            m: summarize({k: v[m] for k, v in rows.items()}) for m in methods
        }
    return reports


def compare(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    previous = load("scale_transfer")
    baseline = load("mobile_repair")
    if runs.keys() != previous.keys() or runs.keys() != baseline.keys():
        raise ValueError("Different products")
    return {
        name: verify(pairs, previous[name], baseline[name])
        for name, pairs in runs.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    for name, pairs in compare(json.loads(args.archive.read_text()), args.root).items():
        for seed, report in pairs.items():
            for method, metrics in report.items():
                print(name, seed, method, metrics)
