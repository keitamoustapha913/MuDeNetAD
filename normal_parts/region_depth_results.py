"""Replace the fixed interior search after the periodic texture stage."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import interior_flow_results as fixed
from . import pose_period_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("fixed", "membership", "median", "both")


def compare(items, original, record, seed):
    baseline = fixed.compare(items, original)
    if (original is None) != (record is None):
        raise ValueError("Region eligibility changed")
    if record is not None:
        limits = np.asarray(record["limits"])
        levels = np.asarray(record["levels"])
        if (
            limits.shape != (2, 2, 2)
            or not np.isfinite(limits).all()
            or limits.min() <= 0
            or levels.shape != (2, 2, 2)
            or not np.isfinite(levels).all()
            or (levels[:, :, 1] < 0).any()
            or not record["test"].keys() <= items.keys()
        ):
            raise ValueError("Invalid reference")
    out = {}
    for key, (total, opts) in baseline.items():
        incoming = opts[0]
        row = [incoming, opts[-1], incoming, incoming, incoming]
        if record is not None and key in record["test"]:
            peaks, masks = record["test"][key]
            peaks = np.asarray(peaks)
            if (
                peaks.shape != (2, 2)
                or not np.isfinite(peaks).all()
                or peaks.max() <= 1
                or len(masks) != 2
            ):
                raise ValueError("Invalid peaks")
            for s, (pair, areas) in enumerate(zip(peaks, masks, strict=True)):
                if len(areas) != 3:
                    raise ValueError("Missing mask")
                for i, (peak, area) in enumerate(
                    zip([*pair, max(pair)], areas, strict=True)
                ):
                    if (peak > 1) != (area is not None):
                        raise ValueError("Wrong alarm decision")
                    if area is None:
                        continue
                    n, h, a = area
                    if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                        raise ValueError("Invalid counts")
                    if SEEDS[s] == seed and not incoming[1]:
                        row[i + 2] = area[1:]
        out[key] = (total, row)
    return out


def report(truth, records, seed):
    archives = [
        json.loads(Path(f"normal_parts_pose_{name}_results.json").read_text())
        for name in ("pair", "trace", "period")
    ]
    original = json.loads(Path("normal_parts_interior_flow_results.json").read_text())
    base = previous.trace.previous.baseline(truth, seed)
    if any(d.keys() != base.keys() for d in [records, original, *archives]):
        raise ValueError("Product set changed")
    rows = []
    for p, items in base.items():
        before = previous.compare(items, *(d[p] for d in archives), seed)
        rows.append((p, compare(before, original[p], records[p], seed)))
    return summarize_rows(rows, METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_region_depth_results.json").read_text())
    for seed in SEEDS:
        print(json.dumps([seed, report(truth, records, seed)]))
