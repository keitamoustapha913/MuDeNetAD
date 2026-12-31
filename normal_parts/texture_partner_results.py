"""Replay all later count-based decisions after replacing attachment observations."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .texture_occupancy_results import using_partners
from .texture_supports_results import texture_rows

METHODS = ("center", "projected", "single", "narrow")


def single(record):
    filtered = deepcopy(record)
    for seed in ("42", "7"):
        run = filtered[seed]
        limit = run["second_limit"]
        if not math.isfinite(limit) or run["second"].keys() != run["images"].keys():
            raise ValueError("Missing second attachment evidence")
        for key, value in run["second"].items():
            if not math.isfinite(value):
                raise ValueError("Invalid secondary attachment")
            if value > limit:
                for name in ("images", "conditional", "outlines"):
                    del run[name][key]
    return filtered


def replace(records, method):
    result = {}
    for product, run in records.items():
        if run is None:
            result[product] = None
            continue
        if set(run) != {"center", "projected", "narrow"}:
            raise ValueError("Missing partner control")
        trial = run["projected" if method == "single" else method]
        if (
            type(trial["conflicts"]) is not int
            or trial["conflicts"] < 0
            or trial["record"] is None
        ):
            raise ValueError("Invalid training evidence")
        result[product] = (
            single(trial["record"])
            if method in ("single", "narrow")
            else trial["record"]
        )
    return result


def partner_rows(truth, seed, records):
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    surface = json.loads(Path("normal_parts_texture_supports_results.json").read_text())
    variants = [dict(texture_rows(truth, seed, surface))]
    for method in METHODS:
        with using_partners(replace(records, method)):
            variants.append(dict(texture_rows(truth, seed, surface)))
    for p, base in variants[0].items():
        yield (
            p,
            {
                k: (t, [variant[p][k][1][-1] for variant in variants])
                for k, (t, _) in base.items()
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("normal_parts_texture_partner_results.json")
    )
    args = parser.parse_args()
    truth = annotations(args.roots)
    records = json.loads(args.report.read_text())
    for seed in (42, 7):
        result = summarize_rows(partner_rows(truth, seed, records), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
