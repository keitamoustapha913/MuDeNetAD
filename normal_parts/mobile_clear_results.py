"""Measure single-edge proposals and review of earlier attachment masks."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .texture_dominance_results import dominance_rows

METHODS = ("unconstrained", "typical", "scaled", "review", "paired")


def individual(base, record):
    rows = {key: (t, [masks[-1]] * 5) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    if (
        not record["images"].keys() <= base.keys()
        or not 0 <= record["limit"] < math.inf
    ):
        raise ValueError("Invalid endpoint reference")
    for key, (score, truth, options) in record["images"].items():
        t, masks = rows[key]
        if truth != t or not record["limit"] < score < math.inf or len(options) != 3:
            raise ValueError("Invalid endpoint proposal")
        for h, a in options:
            if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
                raise ValueError("Invalid overlap")
        if not masks[0][1]:
            masks[1:] = [*options, options[-1]]
        elif masks[0][1] <= 1.1 * options[1][1]:
            masks[-1] = options[-1]
    return rows


def extend(base, record):
    rows = individual(base, record)
    second = individual(rows, record["paired"] if record is not None else None)
    for key, (_, masks) in rows.items():
        masks.append(second[key][1][-1])
    return rows


def clear_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_texture_dominance_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in dominance_rows(truth, seed, prior):
        record = records[p]
        yield p, extend(base, None if record is None else record[str(seed)])


def report(truth, seed, records):
    return summarize_rows(clear_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_clear_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
