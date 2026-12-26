"""Reconcile color abundance proposals with the verified inventory inspector."""

import json
from pathlib import Path

from .abundance_inspector import choose
from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def replay(old, stage, method="selected"):
    inspect(old, stage)
    result = old.copy()
    for key, (t, _, p) in old.items():
        masks = stage["images"][key][1]
        options = [masks.get(f"{i}_1_0.25", [0, 0]) for i in range(3)]
        areas = [row[1] for row in options]
        index = choose(p, areas)
        if method == "fallback" and p:
            continue
        if method == "replace":
            index = 1 if areas[1] else None
        if index is not None:
            result[key] = [t, *options[index]]
    return result


def compare(root, live=None):
    base = read(root / "normal_parts_fragment_search_live.json.xz")
    if set(base) != {"42", "7"} or (live is not None and live.keys() != base.keys()):
        raise ValueError("Different training starts")
    result = {}
    for seed, record in base.items():
        old = record["images"]
        result[seed] = {"before": summarize(old)}
        for name in ("abundance", "relative_abundance"):
            stage = read(root / f"normal_parts_{name}.json.xz")
            for method in ("replace", "fallback", "selected"):
                rows = replay(old, stage, method)
                result[seed][name + "_" + method] = summarize(rows)
                if name == "relative_abundance" and method == "selected":
                    if live is not None:
                        verify_live(live[seed], "mobile", rows)
                    result[seed]["effect"] = change(old, rows)
                    result[seed]["changed"] = {
                        k: [old[k], v] for k, v in rows.items() if old[k] != v
                    }
    return result


if __name__ == "__main__":
    print(json.dumps(compare(Path(".")), allow_nan=False))
