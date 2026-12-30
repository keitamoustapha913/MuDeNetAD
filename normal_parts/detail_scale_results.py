"""Recount fine detail proposals on images with empty predictions."""

import argparse
import json
from pathlib import Path

from .length_recovery_results import recovery_rows
from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations

METHODS = (
    "reduced",
    "reduced_wide",
    "native",
    "native_wide",
    "guarded_reduced",
    "guarded_native",
)


def compare(base, record):
    if set(record) != {"reduced", "native"} or any(v is None for v in record.values()):
        raise ValueError("Both scales are required")
    reduced = extend(base, record["reduced"])
    native = extend(base, record["native"])
    for key, (_, masks) in reduced.items():
        masks.extend(native[key][1][1:])
        for mode, index in (("reduced", 2), ("native", 4)):
            reference = record[mode]
            proposal = reference["images"].get(key)
            strong = proposal and proposal[0] > 1.2 * reference["limit"]
            masks.append(masks[index] if strong else masks[0])
    return reduced


def detail_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_length_recovery_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in recovery_rows(truth, seed, prior):
        yield p, compare(base, records[p])


def report(truth, seed, records):
    return summarize_rows(detail_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_detail_scale_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
