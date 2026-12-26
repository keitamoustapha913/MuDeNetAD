"""Measure both direct replacement and fallback with synthetic surface wear."""

import json
from pathlib import Path

from .component_completion_results import corrected
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change


def evaluate(root):
    base = read(root / "normal_parts_fragment_search_live.json.xz")
    wear = read(root / "normal_parts_bag_wear.json.xz")
    results = {}
    for seed, record in base.items():
        prior = record["images"]
        results[seed] = {"baseline": summarize(prior)}
        for mode in ("3_0", "7_0", "11_0", "11_2", "11_-2"):
            replacement = corrected(prior, [(wear[seed], mode)])
            fallback = {k: v if v[2] else replacement[k] for k, v in prior.items()}
            results[seed][mode] = {
                name: {"metrics": summarize(rows), "changes": change(prior, rows)}
                for name, rows in (("replace", replacement), ("fallback", fallback))
            }
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
