"""Recount radial novelty proposals only where prior predictions were empty."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_faint_results import faint_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations

METHODS = ("typical", "full")


def novelty_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_faint_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in faint_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(novelty_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_novelty_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
