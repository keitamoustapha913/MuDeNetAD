"""Recount masks for unusually small and large openings."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_clear_results import clear_rows
from .multi_vacancy_results import annotations

METHODS = ("circle", "half_pixel", "learned", "stable_circle")


def extend(base, record, seed):
    rows = {key: (t, [masks[-1]] * 5) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    lo, hi = record["bounds"]
    limit = record["limit"]
    if not (
        record["examples"] >= 12
        and lo < hi < math.inf
        and 0 <= limit < math.inf
        and record["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid normal aperture reference")
    j = (42, 7).index(seed)
    for key, (r, s, edge, stable, truth, pairs) in record["images"].items():
        t, masks = rows[key]
        if not (
            t == truth
            and 0 < r < edge <= 78
            and 0 < s <= 255
            and (r >= hi or (r <= lo and s > limit))
            and len(stable) == 2
            and all(type(v) == bool for v in stable)
            and len(pairs) == 4
        ):
            raise ValueError("Invalid opening evidence")
        for h, a in pairs:
            if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
                raise ValueError("Invalid contour count")
        (h, a), (k, b) = pairs[:2]
        if not 0 <= k - h <= b - a:
            raise ValueError("Larger circle lost pixels")
        learned = pairs[2 + j]
        masks[1:] = [pairs[0], pairs[1], learned, pairs[1] if stable[j] else learned]
    return rows


def aperture_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_clear_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in clear_rows(truth, seed, prior):
        yield p, extend(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(aperture_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_aperture_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
