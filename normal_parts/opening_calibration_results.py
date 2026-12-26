"""Cross four opening fits with both saved inventory runs."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect


def evaluate(root):
    base = read(root / "normal_parts_spatial_tip_live.json.xz")
    fits = read(root / "normal_parts_opening_conditional.json.xz")
    if set(base) != {"42", "7"} or set(fits) != {"42", "7", "13", "31"}:
        raise ValueError("Incomplete opening calibration comparison")
    result = {}
    for seed, record in base.items():
        old = record["images"]
        result[seed] = {}
        for start, stage in fits.items():
            inspect(old, stage)
            runs = result[seed][start] = {}
            for method in ("train_all", "val_all", "train_size", "val_size"):
                rows = old.copy()
                for key, (truth, maps) in stage["images"].items():
                    if not old[key][2] and method in maps:
                        rows[key] = [truth, *maps[method]]
                runs[method] = {"scores": summarize(rows), "changes": compare(old, rows)}
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
