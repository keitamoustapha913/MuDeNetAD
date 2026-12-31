"""Recount missing extensions with and without a learned orientation."""

import argparse
import json
import math
from pathlib import Path

from . import pose_shortfall_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("single", "correlation", "oriented")
KEYS = {str(s) for s in SEEDS}


def validate(values):
    if not values.keys() <= KEYS or any(
        not math.isfinite(x) or not 0 <= x <= 255 for x in values.values()
    ):
        raise ValueError("Invalid support score")


def compare(items, record, seed, standalone=False):
    if record is not None:
        if record["test"].keys() != items.keys():
            raise ValueError("Image set changed")
        for row in record["normal"]:
            validate(row)
        limits = {s: min(row[s] for row in record["normal"] if s in row) for s in KEYS}
    out = {}
    for key, (t, masks) in items.items():
        old = [0, 0] if standalone else masks[-1]
        opts = [old] * (len(METHODS) + 1)
        if record is not None:
            values, candidates = record["test"][key]
            validate(values)
            if candidates.keys() != {
                s for s, value in values.items() if value < limits[s]
            }:
                raise ValueError("Wrong alarm decision")
            for pair in candidates.values():
                if len(pair) != 2:
                    raise ValueError("Expected both directions")
                for n, h, a in pair:
                    if n != t or not 0 <= h <= min(t, a) or not 0 <= a <= 640**2:
                        raise ValueError("Invalid counts")
            if not old[1] and str(seed) in candidates:
                plain, oriented = [m[1:] for m in candidates[str(seed)]]
                opts[1] = oriented
                if candidates.keys() == KEYS:
                    opts[2:] = [plain, oriented]
        out[key] = (t, opts)
    return out


def evaluate(base, records, seed, standalone=False):
    if base.keys() != records.keys():
        raise ValueError("Product set changed")
    rows = (
        (p, compare(items, records[p], seed, standalone)) for p, items in base.items()
    )
    return summarize_rows(rows, METHODS)


def baseline(truth, seed):
    data = json.loads(Path("normal_parts_pose_shortfall_results.json").read_text())
    return {
        p: previous.compare(items, data[p], seed)
        for p, items in previous.baseline(truth, seed).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    truth = annotations(roots)
    records = json.loads(Path("normal_parts_pose_pair_results.json").read_text())
    for seed in SEEDS:
        base = baseline(truth, seed)
        for standalone in (True, False):
            print(
                json.dumps(
                    [seed, standalone, evaluate(base, records, seed, standalone)]
                )
            )
