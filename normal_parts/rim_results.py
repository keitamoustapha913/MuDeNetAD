"""Audit silence and replacement policies on the same bag photographs."""

import json
from pathlib import Path

from .fragment_search_results import compare as variants
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read


def policies(old, record):
    for mode, fallback in variants(old, record).items():
        if not mode.endswith("_1"):
            continue
        yield mode + "_fallback", fallback
        replacement = old.copy()
        for key, (truth, maps) in record["images"].items():
            if mode in maps:
                replacement[key] = [truth, *maps[mode]]
        yield mode + "_replace", replacement


def evaluate(root):
    base = read(root / "normal_parts_opening_live.json.xz")
    if set(base) != {"42", "7"}:
        raise ValueError("Missing prior runs")
    result = {}
    for trial in ("erase", "bend"):
        records = read(root / f"normal_parts_rim_{trial}.json.xz")
        if records.keys() != base.keys():
            raise ValueError("Unpaired rim predictions")
        result[trial] = {}
        for seed, record in records.items():
            prior = base[seed]["images"]
            result[trial][seed] = {
                mode: {"changes": compare(prior, rows), "scores": summarize(rows)}
                for mode, rows in policies(prior, record)
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
