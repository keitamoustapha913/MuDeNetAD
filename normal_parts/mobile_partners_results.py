"""Recount disagreement with normal paired lengths on empty predictions."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .texture_expectation_results import texture_rows

METHODS = ("brightness", "core", "profile")


def compare(base, record, seed, *, methods=METHODS):
    images = {}
    if record is not None:
        short, long = record["sizes"]
        if not (
            0 < record["core"] <= record["width"] < short < long < math.inf
            and max(12, 0.7 * record["total"]) <= record["paired"] <= record["total"]
        ):
            raise ValueError("Invalid normal size relation")
        fit = record[str(seed)]
        limit = fit["limit"]
        images = fit["images"]
        if not 0 <= limit < math.inf or not images.keys() <= base.keys():
            raise ValueError("Invalid pair calibration")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * (len(methods) + 1)
        if key in images:
            score, total, pairs = images[key]
            if not limit < score < math.inf or t != total or len(pairs) != len(methods):
                raise ValueError("Invalid length mismatch")
            for h, a in pairs:
                if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
                    raise ValueError("Invalid pixel counts")
            if not prev[1]:
                opts[1:] = pairs
        rows[key] = (t, opts)
    return rows


def partner_rows(truth, seed, records):
    prior = json.loads(
        Path("normal_parts_texture_expectation_results.json").read_text()
    )
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in texture_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(partner_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_partners_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
