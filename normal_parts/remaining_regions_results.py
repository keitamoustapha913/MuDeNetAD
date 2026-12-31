"""Audit additional local proposals after the transferred outline stage."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import rough_refinement_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS
from .remaining_regions import local

METHODS = ("empty", "unrestricted", "texture", "raw_color", "color", "all_regions")


def compare(items, record, *, eligible=True):
    if record is not None:
        limits = np.asarray(record["limits"])
        if (
            limits.ndim != 2
            or limits.shape[1] != 2
            or not len(limits)
            or not np.isfinite(limits).all()
            or limits.min() <= 0
            or not record["test"].keys() <= items.keys()
        ):
            raise ValueError("Invalid reference")
    out = {}
    for key, (total, opts) in items.items():
        old = opts[2]
        row = [old] * (len(METHODS) + 1)
        if record is not None and key in record["test"]:
            peak, *counts = record["test"][key]
            if not np.isfinite(peak) or peak <= 1 or len(counts) != 3:
                raise ValueError("Invalid peak or missing mask")
            for n, h, a in counts:
                if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid pixel counts")
            if not old[1]:
                row[1] = counts[-1][1:]
            row[2] = counts[-1][1:]
            if local(old[1], counts[0][2], counts[-1][2]):
                row[-1] = counts[-1][1:]
                row[3:6] = [m[1:] for m in counts]
            if not eligible:
                row[1:6] = [old] * 5
        out[key] = (total, row)
    return out


def report(truth, records, control, seed):
    earlier = json.loads(Path("normal_parts_rough_refinement_results.json").read_text())
    if not records.keys() == earlier.keys() == control.keys():
        raise ValueError("Product set changed")
    if any(d is not None and d != control[p] for p, d in records.items()):
        raise ValueError("Selected scores changed")
    rows = previous.product_rows(truth, earlier, seed)
    return summarize_rows(
        (
            (p, compare(items, control[p], eligible=records[p] is not None))
            for p, items in rows
        ),
        METHODS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(
        Path("normal_parts_remaining_regions_results.json").read_text()
    )
    control = json.loads(
        Path("normal_parts_remaining_regions_control.json").read_text()
    )
    for seed in SEEDS:
        print(json.dumps([seed, report(truth, records, control, seed)]))
