"""Measure the added coverage of local material proposals on empty masks."""

import argparse
import json
import math
from pathlib import Path

from . import mixture_shortage_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("rough", "grown", "guarded")


def compare(items, record):
    tests = {} if record is None else record["test"]
    if not tests.keys() <= items.keys():
        raise ValueError("Unexpected proposals")
    if record is not None and (
        not record["limits"] or not all(math.isfinite(v) for v in record["limits"])
    ):
        raise ValueError("Invalid limits")
    result = {}
    for key, (total, options) in items.items():
        old = options[-1]
        row = [old] * 4
        if key in tests:
            excess, *counts = tests[key]
            if (
                not math.isfinite(excess)
                or excess <= 0
                or len(counts) != 3
                or counts[-1] not in counts[:2]
            ):
                raise ValueError("Invalid proposal")
            for n, h, a in counts:
                if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid counts")
            if not old[1]:
                row[1:] = [v[1:] for v in counts]
        result[key] = total, row
    return result


def report(truth, records, seed):
    if truth.keys() != records.keys():
        raise ValueError("Unexpected products")
    base = previous.replay(truth, seed, previous.read("mixture_shortage")[str(seed)], 2)
    rows = {p: compare(items, records[p]) for p, items in base.items()}
    changes = {
        p: {k: v for k, v in items.items() if v[1][0] != v[1][-1]}
        for p, items in rows.items()
    }
    return changes, summarize_rows(rows.items(), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = previous.read("material_patch")
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, records, seed)]), flush=True)
