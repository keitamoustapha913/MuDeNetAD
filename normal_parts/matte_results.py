"""Measure standalone and median-area replacement on mobile components."""

import json
from pathlib import Path

from .component_completion_results import corrected
from .logical_scan_results import summarize
from .median_inspector import replay
from .patch_balance_results import read
from .repair_audit import change


def evaluate(root):
    base = read(root / "normal_parts_fragment_search_live.json.xz")
    records = read(root / "normal_parts_bag_matte.json.xz")
    results = {}
    for mode in ("3_0", "7_0", "11_0", "11_2", "11_-2"):
        blank = {k: [t, 0, 0] for k, (t, *_) in base["42"]["images"].items()}
        candidates = {
            s: corrected(blank, [(records[s], mode)]) for s in ("42", "7", "13")
        }
        median = replay(list(candidates.values()))
        results[mode] = {}
        for seed, record in base.items():
            prior = record["images"]
            results[mode][seed] = {}
            for name, masks in (("single", candidates[seed]), ("median", median)):
                for fallback in (True, False):
                    rows = {
                        k: masks[k] if masks[k][2] and (not fallback or not v[2]) else v
                        for k, v in prior.items()
                    }
                    variant = name + ("_fallback" if fallback else "_replace")
                    results[mode][seed][variant] = {
                        "metrics": summarize(rows),
                        "effect": change(prior, rows),
                        "changed": [k for k in rows if rows[k] != prior[k]],
                    }
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
