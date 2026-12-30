"""Recount inventory decisions using the earlier standalone predictions."""

import argparse
import json
import lzma
from pathlib import Path

from .conserved_types import METHODS
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .paired_links_results import link_rows


def extend(base, record):
    images = {}
    if record is not None:
        images = record["images"]
        total = record["train"]
        if (
            not images.keys() <= base.keys()
            or not 0 < record["target"] < record["items"] < 8
            or not 0 < record["threshold"] < record["response"]
            or not 0 < 0.98 * total <= record["consistent"] <= total
            or not 0 < record["cluster_consistent"] <= total
            or min(record["area"], record["radius"], record["val"]) <= 0
        ):
            raise ValueError("Invalid type controls")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (1 + len(METHODS))
        if key in images:
            truth, extra = images[key]
            if (
                truth != t
                or len(extra) != len(METHODS)
                or any(
                    type(h) != int or type(area) != int or not 0 <= h <= min(area, t)
                    for h, area in extra
                )
            ):
                raise ValueError("Invalid type candidate")
            quantity, identity, confirmed, local = extra
            if (
                not (quantity[1] or identity[1])
                or (quantity[1] and confirmed != quantity)
                or (confirmed[1] and confirmed not in (quantity, identity))
                or bool(local[1]) != bool(confirmed[1])
                or (quantity[1] and identity[1] and quantity != identity)
            ):
                raise ValueError("Invalid inventory decision")
            if not prev[1]:
                options = [prev] + extra
        rows[key] = (t, options)
    return rows


def type_rows(truth, seed, records):
    with lzma.open("normal_parts_paired_links_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in link_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(type_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_conserved_types_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
