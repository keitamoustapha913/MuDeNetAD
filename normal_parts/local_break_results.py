"""Audit change detection on silent and competing earlier warnings separately."""

import json
from pathlib import Path

from .fragment_search_results import compare as variants
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change


def misses(base):
    a, b = (r["images"] for r in base.values())
    compare(a, b)
    return {
        k: [t, p, b[k][2]]
        for k, (t, h, p) in a.items()
        if k.startswith("structural_anomalies/") and not h and not b[k][1]
    }


def audit(old, stage):
    options = variants(old, stage)
    result = {}
    for mode, silent in options.items():
        if mode in ("before", "selected"):
            continue
        replace = {
            k: [t, *maps[mode]] if mode in maps else old[k]
            for k, (t, maps) in stage["images"].items()
        }
        result[mode] = {}
        for policy, rows in (("silent", silent), ("replace", replace)):
            result[mode][policy] = {
                "scores": summarize(rows),
                "changes": compare(old, rows),
            }
            if mode.endswith("_1"):
                result[mode][policy]["effect"] = change(old, rows)
    return result


def evaluate(root):
    base = read(root / "normal_parts_spatial_tip_live.json.xz")
    if set(base) != {"42", "7"}:
        raise ValueError("Missing pipeline starts")
    result = {"shared": misses(base)}
    for mode in ("erase", "mixed", "mined", "scene_mixed", "scene_erase"):
        fits = read(root / f"normal_parts_local_break_{mode}.json.xz")
        if fits.keys() != base.keys():
            raise ValueError("Unpaired fits")
        result[mode] = {
            s: audit(record["images"], fits[s]) for s, record in base.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
