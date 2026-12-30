"""Audit filled centers and missing arcs using existing standalone predictions."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_coating_results import coating_rows
from .multi_vacancy_results import annotations

METHODS = ("disk", "center", "contrast", "neural", "review")


def extend(base, record):
    rows = {key: (t, [masks[-1]] * 6) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    if (
        not record["images"].keys() <= base.keys()
        or len(record["limits"]) != 3
        or not all(0 <= v < math.inf for v in record["limits"])
    ):
        raise ValueError("Invalid normal rim controls")
    for key, (mode, score, truth, (a, b)) in record["images"].items():
        t, masks = base[key]
        if truth != t or mode not in (0, 1, 2) or not 1 < score < math.inf:
            raise ValueError("Invalid rim evidence")
        for h, n in (a, b):
            if type(h) != int or type(n) != int or not 0 <= h <= min(t, n):
                raise ValueError("Invalid rim mask")
        opts = rows[key][1]
        if mode == 0:
            if not 0 <= a[0] - b[0] <= a[1] - b[1]:
                raise ValueError("Center outside disk")
            opts[1:] = [a, b, b, b, b]
        else:
            if not masks[-1][1]:
                opts[3:5] = [a, b]
            if b[1]:
                opts[-1] = b
    return rows


def rim_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_coating_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in coating_rows(truth, seed, prior):
        record = records[p]
        yield p, extend(base, None if record is None else record[str(seed)])


def report(truth, seed, records):
    return summarize_rows(rim_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_rim_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
