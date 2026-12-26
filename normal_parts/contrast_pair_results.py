"""Audit agreement, including the intersection and union of retrained masks."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def select(previous, maps, key, threshold):
    if key not in maps:
        return previous
    hits, size = maps[key]
    total_hits, total_size = maps[key + "_union"]
    if not (0 <= total_hits - hits <= total_size - size):
        raise ValueError("Invalid intersection and union")
    if size < total_size * threshold:
        return previous
    return [previous[0], hits, size]


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    singles = read(root / "normal_parts_bag_contrast.json.xz")
    result = {}
    for pair in ("42", "13"):
        record = read(root / f"normal_parts_contrast_pair_{pair}.json.xz")
        if pair == "42":
            for k, (_, maps) in record["images"].items():
                for key in ("3_0", "7_0", "11_0"):
                    if key in maps:
                        a, b = [v["images"][k][1][key] for v in singles.values()]
                        if any(
                            x + y != u + v
                            for x, y, u, v in zip(
                                a, b, maps[key], maps[key + "_union"], strict=True
                            )
                        ):
                            raise ValueError(f"Unmatched single fits on {k}")
        result[pair] = {}
        for seed, prior in base.items():
            old = prior["images"]
            inspect(old, record)
            runs = {}
            for key in ("3_0", "7_0", "11_0"):
                for threshold in (0, 0.5):
                    rows = {
                        k: select(old[k], maps, key, threshold)
                        for k, (_, maps) in record["images"].items()
                    }
                    runs[f"{key}_{threshold}"] = {
                        "scores": summarize(rows),
                        "changes": compare(old, rows),
                        "structural": change(old, rows),
                    }
            result[pair][seed] = runs
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
