"""Recount patch retrieval with and without spatial coordinates."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_reflect_results import reflect_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations

METHODS = ("color", "color_wide", "spatial", "spatial_wide", "guarded")


def compare(base, record):
    if set(record) != {"color", "spatial"} or any(v is None for v in record.values()):
        raise ValueError("Both patch memories are required")
    color = extend(base, record["color"])
    spatial = extend(base, record["spatial"])
    for key, (_, masks) in color.items():
        masks.extend(spatial[key][1][1:])
        proposal = record["spatial"]["images"].get(key)
        masks.append(masks[-1] if proposal and proposal[0] >= 2 else masks[0])
    return color


def patch_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_reflect_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in reflect_rows(truth, seed, prior):
        yield p, compare(base, records[p])


def report(truth, seed, records):
    return summarize_rows(patch_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_patch_address_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
