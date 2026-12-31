"""Audit replacement of the area cutoff on the five-product replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import material_patch_results as baseline
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def compare(items, original, record, seed):
    rows = baseline.compare(items, original)
    if (original is None) != (record is None):
        raise ValueError("Changed material eligibility")
    tests = {} if record is None else record["test"]
    if original is not None and original["test"].keys() != tests.keys():
        raise ValueError("Changed material alarms")
    index = tuple(SEEDS).index(seed)
    result = {}
    for key, (n, v) in rows.items():
        choices = [v[-1]] * 3
        if key in tests:
            gains, counts = tests[key]
            if (
                counts != original["test"][key]
                or len(gains) != 4
                or not np.isfinite(gains).all()
            ):
                raise ValueError("Changed original prediction or invalid scores")
            for j in range(2):
                choices[j + 1] = v[1 + int(gains[2 * j + index] > 0)]
        result[key] = n, choices
    return result


def product_rows(truth, records, seed):
    old = baseline.previous.read("material_patch")
    if records.keys() != truth.keys() or old.keys() != truth.keys():
        raise ValueError("Unexpected product set")
    inputs = baseline.previous.replay(
        truth, seed, baseline.previous.read("mixture_shortage")[str(seed)], 2
    )
    return {p: compare(items, old[p], records[p], seed) for p, items in inputs.items()}


def report(truth, records, seed):
    rows = product_rows(truth, records, seed)
    changes = {
        p: {k: v for k, v in items.items() if any(opt != v[1][0] for opt in v[1][1:])}
        for p, items in rows.items()
    }
    return changes, summarize_rows(rows.items(), ("ordinary", "learned"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = baseline.previous.read("material_outline_choice")
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, records, seed)]), flush=True)
