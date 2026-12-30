"""Audit complementary mixture predictions and compare candidate boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np

from .material_regions_results import region_rows, summarize_rows
from .multi_vacancy_results import annotations
from .region_mixture import METHODS


def extend(base, prior, record):
    if (prior is None) != (record is None):
        raise ValueError("Region eligibility changed")
    images = {}
    if record is not None:
        k = len(prior["areas"]) - 1
        limits = np.asarray(record["limits"])
        if (
            record["areas"] != prior["areas"]
            or limits.shape != (k, 2, 4)
            or not np.all((limits == 0) | ((limits >= 0.01) & (limits <= 0.5)))
        ):
            raise ValueError("Invalid mixture controls")
        images = record["images"]
        if not images.keys() <= base.keys():
            raise ValueError("Unexpected mixture candidates")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        extras = [[0, 0]] * len(METHODS)
        if key in images:
            truth, roles, extras = images[key]
            if (
                t != truth
                or len(roles) != 2
                or not any(roles)
                or len(extras) != len(METHODS)
                or any(not 0 <= h <= min(p, t) for h, p in extras)
            ):
                raise ValueError("Invalid counts")
            for ids, (_, area) in zip(roles, extras[:2], strict=True):
                if (
                    sorted(set(ids)) != ids
                    or any(j < 1 or j > k for j in ids)
                    or bool(ids) != bool(area)
                ):
                    raise ValueError("Invalid mixture region")
            if not roles[1] and extras[-1][1]:
                raise ValueError("Outline without weighted alarm")
            if roles[0] == roles[1] and extras[0] != extras[1]:
                raise ValueError("Identical regions produced different masks")
        rows[key] = (t, [prev] + ([prev] * len(METHODS) if prev[1] else extras))
    return rows


def mixture_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_material_regions_results.json").read_text())[
        str(seed)
    ]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in region_rows(truth, seed, prior):
        yield p, extend(base, prior[p], records[p])


def report(truth, seed, records):
    return summarize_rows(mixture_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_region_mixture_results.json").read_text())
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
