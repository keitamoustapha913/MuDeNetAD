"""Recount sparse, neural and convex masks for abnormal end colors."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_support_results import support_rows
from .multi_vacancy_results import annotations

METHODS = ("votes", "completion", "hull")


def extend(base, record, seed, *, convex=True):
    if seed not in (42, 7):
        raise ValueError("No matching completion model")
    rows = {key: (t, [masks[-1]] * 4) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    if not (
        record["samples"] >= 24
        and 0 < record["limit"] < math.inf
        and record["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid normal color reference")
    for key, (score, truth, pairs) in record["images"].items():
        t, masks = base[key]
        if truth != t or not record["limit"] < score < math.inf or len(pairs) != 4:
            raise ValueError("Invalid color evidence")
        for h, a in pairs:
            if type(h) != int or type(a) != int or not 0 <= h <= min(a, t):
                raise ValueError("Invalid color mask")
        (hits, area), (h, a) = pairs[0], pairs[-1]
        if convex and not 0 <= h - hits <= a - area:
            raise ValueError("Convex mask lost votes")
        if not masks[-1][1]:
            rows[key] = (
                t,
                [masks[-1], pairs[0], pairs[1 if seed == 42 else 2], pairs[-1]],
            )
    return rows


def chroma_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_support_results.json").read_text())[
        str(seed)
    ]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in support_rows(truth, seed, prior):
        yield p, extend(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(chroma_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_chroma_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
