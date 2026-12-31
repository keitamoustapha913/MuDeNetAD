"""Measure what repeated item views add to the learned outline replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import material_outline_choice_results as prior
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("peak", "view", "color", "average", "aligned")


def compare(items, record):
    test = {} if record is None else record["test"]
    if not test.keys() <= items.keys():
        raise ValueError("Unexpected item images")
    if record is not None:
        if not record["models"]:
            raise ValueError("Missing models")
        for size, radius, limits in record["models"]:
            if (
                size < 2
                or radius <= 0
                or len(limits) != 5
                or not np.isfinite(limits).all()
            ):
                raise ValueError("Invalid item model")
    out = {}
    for key, (total, options) in items.items():
        old = options[-1]
        row = [old] * (len(METHODS) + 1)
        if key in test:
            counts = test[key]
            if len(counts) != len(METHODS) or not any(counts):
                raise ValueError("Missing item proposals")
            for j, values in enumerate(counts, 1):
                if values is None:
                    continue
                n, h, a = values
                if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid item counts")
                if not old[1]:
                    row[j] = values[1:]
        out[key] = total, row
    return out


def combine(items, first, second):
    if (first is None) != (second is None):
        raise ValueError("Item eligibility changed")
    a = compare(items, first)
    b = compare(items, second)
    return {k: (n, v + [v[3] if v[3][1] else b[k][1][3]]) for k, (n, v) in a.items()}


def product_rows(truth, archive, seed):
    records = archive[str(seed)]
    other = archive[str(next(s for s in SEEDS if s != seed))]
    if records.keys() != other.keys():
        raise ValueError("Missing second model")
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    old = json.loads(
        Path("normal_parts_material_outline_choice_results.json").read_text()
    )
    rows = prior.product_rows(truth, old, seed)
    return {p: combine(items, records[p], other[p]) for p, items in rows.items()}


def report(truth, archive, seed):
    data = product_rows(truth, archive, seed)
    changes = {
        p: {k: v for k, v in items.items() if any(opt != v[1][0] for opt in v[1][1:])}
        for p, items in data.items()
    }
    return changes, summarize_rows(data.items(), METHODS + ("paired",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_item_detail_results.json").read_text())
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, records, seed)]), flush=True)
