"""Cross-check repeat training, rotated limits and paired dim predictions."""

import json
from pathlib import Path

from .dim_conflict_results import policies
from .local_trace_results import compare
from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    first = read(root / "normal_parts_dim_conflict.json.xz")
    turned = read(root / "normal_parts_turned_repetition.json.xz")
    fits = read(root / "normal_parts_confirmed_dim.json.xz")
    if (
        set(base) != {"42", "7"}
        or set(first) != {"42", "7", "13", "31"}
        or turned.keys() != first.keys()
        or set(fits) != set(first) | {"17", "23"}
    ):
        raise ValueError("Missing comparisons")
    result = {}
    for s, record in base.items():
        old = record["images"]
        result[s] = {}
        for seed, stage in fits.items():
            runs = stage["runs"]
            if runs.keys() != base.keys() or {
                k: v["candidate"] for k, v in runs["42"].items()
            } != {k: v["candidate"] for k, v in runs["7"].items()}:
                raise ValueError("Inconsistent proposals")
            if seed in first:
                inspect(old, turned[seed])
                if stage["limits"] != first[seed]["limits"] or any(
                    turned[seed]["limits"][k] != v for k, v in stage["turned"].items()
                ):
                    raise ValueError("Changed normal calibration")
                for k, v in runs[s].items():
                    if "pooled_strength" not in turned[seed]["images"][k][1]:
                        raise ValueError("No second prediction")
                    subset(v["candidate"], first[seed]["runs"][s][k]["candidate"])
            new = policies(old, runs[s])["disjoint"]
            result[s][seed] = {
                "scores": summarize(new),
                "changes": compare(old, new),
                "effect": change(old, new),
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
