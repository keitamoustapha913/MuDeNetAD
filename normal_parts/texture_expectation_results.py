"""Recount excess texture after earlier stages have abstained."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations
from .patch_address_results import patch_rows

METHODS = ("raw", "neural", "margin", "wide", "guarded")


def compare(base, record, seed):
    if set(record) != {"raw", "42", "7"} or any(v is None for v in record.values()):
        raise ValueError("Both fits and the texture control are required")
    raw = extend(base, record["raw"])
    fit = record[str(seed)]
    neural = extend(base, fit)
    rows = {}
    for key, (t, (prior, _, control)) in raw.items():
        _, small, wide = neural[key][1]
        candidate = fit["images"].get(key)
        accept = candidate and candidate[0] > 1.15 * fit["limit"]
        rows[key] = (
            t,
            [
                prior,
                control,
                wide,
                small if accept else prior,
                wide if accept else prior,
                wide if candidate and candidate[0] > 1.5 * fit["limit"] else prior,
            ],
        )
    return rows


def texture_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_patch_address_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in patch_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(texture_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_texture_expectation_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
