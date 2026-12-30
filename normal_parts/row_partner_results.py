"""Recount displaced attachments with straight and learned path margins."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations
from .patch_conflict_results import conflict_rows, load_records

METHODS = (
    "empty",
    "straight",
    "replace",
    "expand",
    "openings",
    "paths",
    "grouped",
    "quantiles",
)


def compare(base, record, seed):
    if record is None:
        return {k: (t, [m[-1]] * (1 + len(METHODS))) for k, (t, m) in base.items()}
    if not (
        0.95 <= record["rate"] <= 1
        and record["pairs"] >= 1
        and 5 <= record["pitch"] <= 30
    ):
        raise ValueError("Invalid normal support measurements")
    run = record[str(seed)]
    if not run["images"].keys() == run["outlines"].keys() == run["conditional"].keys():
        raise ValueError("Incomplete attachment outlines")
    rows = extend(base, run)
    for key, (_, masks) in rows.items():
        prev = masks[0]
        proposal = run["images"].get(key)
        replacement = proposal[2][-1] if proposal else prev
        straight = proposal[2][0] if proposal else prev
        extra = run["outlines"].get(key, [prev, prev])
        conditional = run["conditional"].get(key)
        variants = [prev, prev]
        if proposal:
            n, *variants = conditional
            if type(n) != int or not 2 <= n <= 6:
                raise ValueError("Invalid row count")
        if (
            len(extra) != 2
            or len(variants) != 2
            or any(
                type(h) != int or type(a) != int or not 0 <= h <= min(a, rows[key][0])
                for h, a in (*extra, *variants)
            )
        ):
            raise ValueError("Invalid outline counts")
        h, a = extra[0]
        if not 0 <= h - replacement[0] <= a - replacement[1]:
            raise ValueError("Openings removed corridor pixels")
        masks[1:] = [
            replacement if not prev[1] else prev,
            straight,
            replacement,
            replacement if replacement[1] > 2 * prev[1] else prev,
            *extra,
            *variants,
        ]
    return rows


def partner_rows(truth, seed, records):
    prior = load_records(Path("normal_parts_patch_conflict_results.jsonl"))
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in conflict_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(partner_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_row_partner_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
