"""Audit inventory corrections while keeping independent shortage signals."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_spectrum_results import spectrum_rows
from .multi_vacancy_results import annotations

METHODS = ("fragments", "identity", "disk", "difference")


def choose(previous, region, shortage, missing, scores, limits, local):
    fragment, penalty, distance = scores
    limit, cutoff, maximum = limits
    options = [previous] * (len(METHODS) + 1)
    if shortage or (previous[1] and previous[1] != region[1]):
        return options
    if missing:
        if previous[1] and fragment > limit:
            options[1] = options[-1] = local[1]
            options[-2] = local[0]
    elif penalty > cutoff and distance <= maximum:
        options[2:] = [region] * 3
    elif previous[1]:
        options[2] = options[-1] = local[1]
        options[-2] = local[0]
    return options


def extend(base, record, prior, mobile):
    if (record is not None) != ("fit" in mobile):
        raise ValueError("Mobile eligibility changed")
    images = {}
    if record is not None:
        k = record["count"]
        limits = record["limits"]
        images = record["images"]
        if (
            k != mobile["proposal"][4]
            or record["threshold"] != mobile["fit"]["threshold"]
            or len(limits) != 3
            or not all(math.isfinite(x) and x >= 0 for x in limits)
            or not images.keys() <= base.keys()
        ):
            raise ValueError("Invalid mobile controls")
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            for n in (k - 1, k):
                expected = mobile[group][n] if n < len(mobile[group]) else 0
                actual = sum(
                    row[1] == n and key.startswith(group + "/")
                    for key, row in images.items()
                )
                if expected != actual:
                    raise ValueError("Changed component counts")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [prev] * (len(METHODS) + 1)
        if key in images and prior and key in prior["images"]:
            actual, n, scores, local = images[key]
            if (
                actual != t
                or n not in (k - 1, k)
                or len(scores) != 3
                or not all(map(math.isfinite, scores))
                or len(local) != 2
                or any(not 0 <= h <= min(a, t) for h, a in local)
            ):
                raise ValueError("Invalid recheck counts")
            (h, a), (u, b) = local
            if u > h or b - u > a - h:
                raise ValueError("Difference outside disk")
            (amount, rest), (_, hits, area) = prior["images"][key]
            mass, residual = prior["minimum"]
            options = choose(
                prev,
                [hits, area],
                amount < mass and rest < residual / 2,
                n < k,
                scores,
                limits,
                local,
            )
        rows[key] = (t, options)
    return rows


def recheck_rows(truth, seed, records):
    with lzma.open("normal_parts_mobile_spectrum_results.json.xz") as f:
        prior = json.load(f)[str(seed)]
    mobile = json.loads(Path("normal_parts_mobile_counts_results.json").read_text())[
        str(seed)
    ]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in spectrum_rows(truth, seed, prior):
        yield p, extend(base, records[p], prior[p], mobile[p])


def report(truth, seed, records):
    return summarize_rows(recheck_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    with lzma.open("normal_parts_mobile_recheck_results.json.xz") as f:
        archive = json.load(f)
    for seed, rows in archive.items():
        for product, groups in report(truth, seed, rows).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
