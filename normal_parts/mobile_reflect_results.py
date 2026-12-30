"""Compare cross-section and color refinements on earlier warnings."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_aperture_results import aperture_rows
from .multi_vacancy_results import annotations

METHODS = ("valleys", "shoulders", "color", "combined")


def extend(base, record):
    rows = {key: (t, [masks[-1]] * 5) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    if (
        not record["images"].keys() <= base.keys()
        or len(record["limits"]) != 6
        or min(record["limits"]) < 1
    ):
        raise ValueError("Invalid color reference")
    for key, (mode, score, truth, (a, b)) in record["images"].items():
        t, masks = rows[key]
        if truth != t or mode not in ("ridge", "color") or not 0 < score < math.inf:
            raise ValueError("Invalid reflection evidence")
        for h, n in (a, b):
            if type(h) != int or type(n) != int or not 0 <= h <= min(t, n):
                raise ValueError("Invalid reflection count")
        if mode == "ridge" and not 0 <= b[0] - a[0] <= b[1] - a[1]:
            raise ValueError("Lost ridge pixels")
        if not masks[0][1]:
            continue
        if mode == "ridge":
            masks[1], masks[2], masks[4] = a, b, b
        elif score > 1.5 and 0 < a[1] <= b[1] <= 1.5 * a[1]:
            masks[3:] = [b, b]
    return rows


def reflect_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_aperture_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in aperture_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(reflect_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_reflect_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
