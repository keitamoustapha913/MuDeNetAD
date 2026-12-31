"""Recount conditional surface detail with resolution and texture controls."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .surface_slit_results import slit_rows

SOURCES = ("reduced", "native")
METHODS = tuple(
    f"{source}_{mode}" for source in SOURCES for mode in ("raw", "mean", "fine")
) + ("agreement",)


def compare(base, record, seed):
    rows = {k: (t, [m[1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if record is None:
        return rows
    if set(record) != set(SOURCES) | {"intersection"}:
        raise ValueError("Missing resolution control")
    for j, name in enumerate(SOURCES):
        run = record[name][str(seed)]
        limits = run["limits"]
        if (
            len(limits) != 3
            or not all(map(math.isfinite, limits))
            or not run["images"].keys() <= base.keys()
        ):
            raise ValueError("Invalid normal calibration")
        for key, (total, peaks, options) in run["images"].items():
            t, masks = rows[key]
            if t != total or len(peaks) != 3 or len(options) != 3 or not any(options):
                raise ValueError("Invalid surface record")
            for i, (peak, limit, pair) in enumerate(
                zip(peaks, limits, options, strict=True)
            ):
                if not math.isfinite(peak) or (peak > limit) != (pair is not None):
                    raise ValueError("Threshold mismatch")
                if pair is None:
                    continue
                h, a = pair
                if (
                    type(h) is not int
                    or type(a) is not int
                    or not 0 <= h <= min(t, a)
                    or not 0 < a <= 640**2
                ):
                    raise ValueError("Invalid surface counts")
                if not masks[0][1]:
                    masks[1 + 3 * j + i] = pair
    joint = record["intersection"][str(seed)]
    fine = {
        k: v[2][2] for k, v in record["reduced"][str(seed)]["images"].items() if v[2][2]
    }
    mean = {
        k: v[2][1] for k, v in record["native"][str(seed)]["images"].items() if v[2][1]
    }
    if joint.keys() != fine.keys() & mean.keys():
        raise ValueError("Missing or unexpected intersection")
    for k, (h, a) in joint.items():
        total, options = rows[k]
        left, right = fine[k], mean[k]
        hits = left[0] + right[0] - h
        area = left[1] + right[1] - a
        if (
            type(h) is not int
            or type(a) is not int
            or not 0 <= h <= min(left[0], right[0])
            or not 0 <= a - h <= min(left[1] - left[0], right[1] - right[0])
            or hits > total
            or area > 640**2
        ):
            raise ValueError("Invalid intersection")
        if a and not options[0][1]:
            options[-1] = [hits, area]
    return rows


def native_rows(truth, seed, records):
    previous = json.loads(Path("normal_parts_surface_slit_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in slit_rows(truth, seed, previous):
        if (previous[p] is None) != (records[p] is None):
            raise ValueError("Material eligibility changed")
        yield p, compare(base, records[p], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--archive", type=Path, default=Path("normal_parts_native_surface_results.json")
    )
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(args.archive.read_text())
    for seed in (42, 7):
        result = summarize_rows(native_rows(truth, seed, archive), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
