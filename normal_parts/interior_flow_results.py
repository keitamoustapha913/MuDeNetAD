"""Recount optional interior corrections after the repeating texture check."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import pose_period_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def compare(items, record):
    if record is not None:
        limits = np.asarray(record["limits"])
        if (
            limits.shape != (2,)
            or not np.isfinite(limits).all()
            or limits.min() <= 0
            or record["test"].keys() != items.keys()
        ):
            raise ValueError("Invalid reference or changed image set")
    rows = {}
    for key, (total, options) in items.items():
        incoming = options[-1]
        row = [incoming] * 3
        if record is not None:
            peaks, masks = record["test"][key]
            if (
                len(peaks) != 3
                or not np.isfinite(peaks).all()
                or peaks[-1] > min(peaks[:2])
                or len(masks) != 2 * int(peaks[-1] > 1)
            ):
                raise ValueError("Invalid joint alarm")
            for n, h, a in masks:
                if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid counts")
            if masks:
                (_, h, a), (_, h2, a2) = masks
                if not 0 <= h2 - h <= a2 - a:
                    raise ValueError("Inconsistent nested outlines")
                if not incoming[1]:
                    row[1:] = [m[1:] for m in masks]
        rows[key] = (total, row)
    return rows


def report(truth, records, seed):
    archives = [
        json.loads(Path(f"normal_parts_pose_{name}_results.json").read_text())
        for name in ("pair", "trace", "period")
    ]
    base = previous.trace.previous.baseline(truth, seed)
    if any(d.keys() != base.keys() for d in [records, *archives]):
        raise ValueError("Product set changed")
    rows = []
    for p, items in base.items():
        before = previous.compare(items, *(d[p] for d in archives), seed)
        rows.append((p, compare(before, records[p])))
    return summarize_rows(rows, ("narrow", "wide"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_interior_flow_results.json").read_text())
    for seed in SEEDS:
        print(json.dumps([seed, report(truth, records, seed)]))
