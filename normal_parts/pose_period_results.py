"""Audit a texture-based shortfall check inserted before the learned pair decision."""

import argparse
import json
import math
from pathlib import Path

from . import pose_trace_results as trace
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("single", "empty", "peak", "aligned", "unrestricted", "paired")


def compare(items, original, learned, record, seed):
    baseline = trace.compare(items, original, learned, seed)
    if record is None:
        return {
            k: (t, [opts[-1]] * (len(METHODS) + 1)) for k, (t, opts) in baseline.items()
        }
    if original is None or record["test"].keys() != items.keys():
        raise ValueError("Changed pose products or photos")
    limits = record["limits"]
    span = record["span"]
    if (
        limits.keys() != trace.KEYS
        or not all(math.isfinite(x) for x in limits.values())
        or not 0 < span < 640
        or not 0 < record["wave"] <= 256
    ):
        raise ValueError("Invalid healthy reference")
    out = {}
    for k, (t, opts) in baseline.items():
        scores, masks = record["test"][k]
        if scores.keys() != original["test"][k][0].keys() or any(
            len(x) != 2 or not all(map(math.isfinite, x)) for x in scores.values()
        ):
            raise ValueError("Changed pose scores")
        if masks.keys() != {s for s, x in scores.items() if max(x) > limits[s]}:
            raise ValueError("Wrong alarm decision")
        for s, pair in masks.items():
            if len(pair) != 2 + int(min(scores[s]) > 0):
                raise ValueError("Missing mask")
            for n, h, a in pair:
                if n != t or not 0 <= h <= min(t, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid pixel counts")
        candidates = [opts[-1]] * (len(METHODS) + 1)
        if str(seed) in masks:
            peak, aligned = [a[1:] for a in masks[str(seed)][:2]]
            small = opts[0][1] < span**2
            if small:
                candidates[1] = aligned
            if masks.keys() == trace.KEYS:
                if not opts[0][1]:
                    candidates[2] = aligned
                if small:
                    candidates[3:5] = [peak, aligned]
                candidates[5] = aligned
                candidates[6] = candidates[4]
                if opts[0][1] > span * sum(record["sizes"]) and all(
                    len(pair) == 3 for pair in masks.values()
                ):
                    candidates[6] = masks[str(seed)][2][1:]
        out[k] = (t, candidates)
    return out


def evaluate(base, original, learned, records, seed):
    if not base.keys() == original.keys() == learned.keys() == records.keys():
        raise ValueError("Changed product sets")
    rows = (
        (p, compare(items, original[p], learned[p], records[p], seed))
        for p, items in base.items()
    )
    return summarize_rows(rows, METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    archives = [
        json.loads(Path(f"normal_parts_pose_{name}_results.json").read_text())
        for name in ("pair", "trace", "period")
    ]
    for seed in SEEDS:
        base = trace.previous.baseline(truth, seed)
        print(json.dumps([seed, evaluate(base, *archives, seed)]))
