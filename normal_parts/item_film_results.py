"""Recount foreground-aware film candidates, including displaced earlier masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import item_detail_results as prior
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("plain", "signed", "first", "second", "joint", "empty")


def compare(items, record):
    tests = {} if record is None else record["test"]
    if not tests.keys() <= items.keys():
        raise ValueError("Unexpected proposals")
    if record is not None:
        if not record["limits"]:
            raise ValueError("Missing models")
        for floor, plain, signed, bound in record["limits"]:
            if (
                not 0 <= floor <= 1
                or len(plain) != 2
                or len(signed) != 2
                or not np.isfinite([*plain, *signed, bound]).all()
            ):
                raise ValueError("Invalid calibration")
    out = {}
    for key, (total, options) in items.items():
        prev = options[-1]
        row = [prev] * (len(METHODS) + 1)
        if key in tests:
            values = tests[key]
            if len(values) != 5 or not any(values):
                raise ValueError("Missing controls")
            for j, counts in enumerate(values, 1):
                if counts is None:
                    continue
                n, h, a = counts
                if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid counts")
                row[j] = [h, a]
            if values[4] is not None:
                _, h, a = values[4]
                for option in values[1:4]:
                    if option is None or option[1] < h or option[2] - option[1] < a - h:
                        raise ValueError("Joint pixels outside controls")
                if not prev[1]:
                    row[-1] = row[5]
        out[key] = total, row
    return out


def report(truth, records, seed):
    if records.keys() != truth.keys():
        raise ValueError("Changed product sets")
    archive = json.loads(Path("normal_parts_item_detail_results.json").read_text())
    rows = prior.product_rows(truth, archive, seed)
    data = {p: compare(items, records[p]) for p, items in rows.items()}
    changes = {
        p: {k: v for k, v in items.items() if v[1][0] != v[1][5]}
        for p, items in data.items()
    }
    return changes, summarize_rows(data.items(), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_item_film_results.json").read_text())
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, records, seed)]), flush=True)
