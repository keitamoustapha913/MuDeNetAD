"""Recount missing material on photos where earlier detectors abstained."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .material_regions import METHODS
from .mobile_break_results import delta
from .mobile_counts_results import inventory_rows
from .multi_vacancy_results import annotations, metrics


def extend(base, record):
    images = {}
    if record is not None:
        areas = record["areas"]
        limits = np.asarray(record["limits"])
        if (
            len(areas) < 3
            or any(type(a) is not int or a <= 0 for a in areas)
            or sum(areas) % 96
            or sum(areas) > 96**2
            or limits.shape != (len(METHODS), len(areas) - 1)
            or not np.all((0 <= limits) & (limits <= 0.5))
            or np.any(limits[2] > limits[1])
        ):
            raise ValueError("Invalid material regions or calibration")
        images = record["images"]
        if not images.keys() <= base.keys():
            raise ValueError("Unknown material candidate")
    result = {}
    for key, (t, masks) in base.items():
        previous = masks[2]
        actual, extra = images.get(key, (t, [[0, 0]] * len(METHODS)))
        if (
            actual != t
            or len(extra) != len(METHODS)
            or any(not 0 <= h <= min(p, t) for h, p in extra)
        ):
            raise ValueError("Invalid material counts")
        _, (h, p), (u, v) = extra
        if u > h or v - u > p - h:
            raise ValueError("Conservative mask exceeds material mask")
        result[key] = (
            t,
            [previous] + ([previous] * len(METHODS) if previous[1] else extra),
        )
    return result


def region_rows(truth, seed, records):
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")

    def archive(name):
        return json.loads(Path(f"normal_parts_mobile_{name}_results.json").read_text())[
            str(seed)
        ]

    prior = archive("counts")
    current = deepcopy(prior)
    for p, row in archive("break").items():
        current[p]["breaks"] = row
    for p, review in delta(current, prior).items():
        for key, (_, options) in review["changes"].items():
            prior[p]["images"][key][1][1] = options[-1]
    for p, rows in inventory_rows(truth, seed, prior):
        data = extend(rows, records[p])
        yield p, data


def summarize_rows(rows, methods):
    combined = {}
    results = {}

    def summarize(items):
        return {
            group: {
                name: metrics(items, group, i)
                for i, name in enumerate(("previous", *methods))
            }
            for group in ("logical_anomalies", "structural_anomalies", "combined")
        }

    for p, data in rows:
        results[p] = summarize(data)
        combined.update({key + "@" + p: row for key, row in data.items()})
    results["all"] = summarize(combined)
    return results


def report(truth, seed, records):
    return summarize_rows(region_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_material_regions_results.json").read_text())
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
