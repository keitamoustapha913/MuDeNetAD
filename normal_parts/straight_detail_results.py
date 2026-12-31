"""Recount path-following surface masks at three dilation widths."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .repeat_detail_results import detail_rows

METHODS = tuple(
    f"{mode}_{size}" for mode in ("straight", "curved") for size in (1, 7, 3)
)


def compare(base, record, seed):
    rows = {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if record is None:
        return rows
    run = record["runs"][str(seed)]
    limits = run["limits"]
    if (
        len(limits) != 2
        or any(
            len(row) != 4 or not all(1 <= x < math.inf for x in row) for row in limits
        )
        or not run["images"].keys() <= base.keys()
        or record["turns"] not in (0, 1)
        or record["radius"] < 1
    ):
        raise ValueError("Invalid path calibration")
    for key, (total, options) in run["images"].items():
        t, masks = rows[key]
        if total != t or len(options) != 2 or not any(options):
            raise ValueError("Invalid path observation")
        for i, option in enumerate(options):
            if option is None:
                continue
            peaks, counts = option
            if (
                len(peaks) != 4
                or len(counts) != 3
                or not all(v is None or math.isfinite(v) for v in peaks)
                or not any(
                    v is not None and v > limit
                    for v, limit in zip(peaks, limits[i], strict=True)
                )
            ):
                raise ValueError("Missing surface evidence")
            h0 = a0 = 0
            for j, (h, a) in enumerate(counts):
                if (
                    type(h) is not int
                    or type(a) is not int
                    or not 0 <= h <= min(t, a)
                    or not 0 < a <= 640**2
                    or not 0 <= h - h0 <= a - a0
                ):
                    raise ValueError("Invalid nested path masks")
                h0, a0 = h, a
                if not masks[0][1]:
                    masks[1 + 3 * i + (0, 2, 1)[j]] = [h, a]
    return rows


def path_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_repeat_detail_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in detail_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(path_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_straight_detail_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
