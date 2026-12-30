"""Recount checked residuals for empty and broad inventory predictions."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ends_results import end_rows
from .multi_vacancy_results import annotations

METHODS = ("empty", "review", "envelope", "protected")


def choose(previous, core, wide, *, protected):
    options = [previous] * 5
    if not previous[1]:
        options[1] = core
    elif not 1.75 * core[1] < previous[1] < 4 * core[1]:
        return options
    options[2:] = [core, wide, previous if protected else core]
    return options


def extend(base, record):
    rows = {key: (t, [masks[-1]] * 5) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    if not (
        record["examples"] >= 12
        and 0 < record["level"] < 255
        and 0 <= record["limit"] <= record["unchecked"] < math.inf
        and 0 <= record["extra"] <= 1
        and record["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid normal support reference")
    for key, (score, extra, truth, (core, wide)) in record["images"].items():
        t, masks = base[key]
        if truth != t or not -1 <= extra <= 1 or not record["level"] < score <= 255:
            raise ValueError("Invalid match evidence")
        for h, a in (core, wide):
            if type(h) != int or type(a) != int or not 0 <= h <= min(a, t):
                raise ValueError("Invalid overlap")
        if (
            core[1] <= 1.75 * record["limit"]
            or not 0 <= wide[0] - core[0] <= wide[1] - core[1]
        ):
            raise ValueError("Invalid region extension")
        # A familiar extra landmark can explain a large inventory warning.
        protected = extra > record["extra"] or core[1] <= 0.75 * record["unchecked"]
        rows[key] = t, choose(masks[-1], core, wide, protected=protected)
    return rows


def support_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_ends_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in end_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(support_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_support_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive[str(seed)]).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
