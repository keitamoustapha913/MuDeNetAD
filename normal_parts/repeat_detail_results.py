"""Audit restoration of fine detail on automatically located moving landmarks."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .repeat_detail import METHODS, select
from .surface_agreement_results import agreement_rows


def compare(base, record, seed):
    rows = {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if record is None:
        return rows
    idx = {42: 1, 7: 2}[seed]
    limits, floor = record["limits"], record["floor"]
    if (
        len(limits) != 3
        or not all(map(math.isfinite, limits))
        or not -1 <= floor <= 1
        or not record["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid landmark calibration")
    for key, (total, score, peaks, counts) in record["images"].items():
        t, masks = rows[key]
        if (
            total != t
            or not -1 <= score <= 1
            or len(peaks) != 3
            or not all(map(math.isfinite, peaks))
            or len(counts) != 3
            or not any(a > b for a, b in zip(peaks, limits))
        ):
            raise ValueError("Invalid landmark observations")
        for pair in counts:
            if len(pair) != 2:
                raise ValueError("Missing dilation control")
            h0 = a0 = 0
            for h, a in pair:
                if (
                    type(h) is not int
                    or type(a) is not int
                    or not 0 <= h <= min(t, a)
                    or a > 640**2
                    or not 0 <= h - h0 <= a - a0
                ):
                    raise ValueError("Invalid landmark counts")
                h0, a0 = h, a
        if not masks[0][1]:
            for j, choice in enumerate(select(peaks, limits, score, floor, idx), 1):
                if choice is not None:
                    i, w = choice
                    masks[j] = counts[i][w]
    return rows


def detail_rows(truth, seed, records):
    prior = json.loads(Path(f"normal_parts_surface_agreement_{seed}.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in agreement_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(detail_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_repeat_detail_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
