"""Measure partner-conditioned missing spans after the duplicate check."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_partners_results import compare, partner_rows
from .multi_vacancy_results import annotations

METHODS = ("shortest", "partner", "aligned", "inventory")


def truncated_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_partners_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in partner_rows(truth, seed, prior):
        record = records[p]
        if record is not None and (
            prior[p] is None
            or any(
                record[key] != prior[p][key]
                for key in ("sizes", "core", "width", "paired", "total")
            )
        ):
            raise ValueError("Normal paired lengths changed")
        yield p, compare(base, record, seed, methods=METHODS)


def report(truth, seed, records):
    return summarize_rows(truncated_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_truncated_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
