"""Combine independently measured product results using exact pixel totals."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import TARGETS, report


def combine(rows):
    n, h, a, count, overlap, _, healthy, alarms = map(sum, zip(*rows, strict=True))
    mean = sum(r[3] * r[5] for r in rows) / count
    return 200 * h / (n + a), mean, count - overlap, healthy, alarms


def summarize(rows, baseline):
    by_product = {p: variants for _, p, _, variants in rows}
    if len(by_product) != len(rows) or set(by_product) != set(baseline):
        raise ValueError("Missing or repeated product")
    if len({(s, a) for s, _, a, _ in rows}) != 1:
        raise ValueError("Mixed fits")
    methods = ("prior", "inventory", "trim95", "whole")
    for p, variants in by_product.items():
        if set(variants) != set(methods):
            raise ValueError("Missing variant")
        for group in TARGETS:
            n, h, a, count, overlap, mean, good, alarms = variants["prior"][group]
            base = baseline[p][group]
            if [n, h, a, count, overlap, mean, good, alarms] != [
                base[k]
                for k in (
                    "actual_pixels",
                    "correct_pixels",
                    "predicted_pixels",
                    "count",
                    "overlap",
                    "mean",
                    "healthy",
                    "healthy_alarms",
                )
            ]:
                raise ValueError("Unverified baseline")
            for scores in variants.values():
                r = scores[group]
                if (r[0], r[3], r[6], r[7]) != (n, count, good, alarms):
                    raise ValueError("Changed evaluation population or healthy alarms")
    for method in methods:
        passed = 0
        for group, target in TARGETS.items():
            vals = [v[method][group] for v in by_product.values()]
            passed += sum(200 * v[1] > target * (v[0] + v[2]) for v in vals)
            yield method, group, *combine(vals)
        yield method, "passed", passed, len(TARGETS) * len(rows)


if __name__ == "__main__":
    entries = [
        json.loads(line)
        for path in sys.argv[1:]
        for line in Path(path).read_text().splitlines()
    ]
    for seed, inspector in sorted({(s, a) for s, _, a, _ in entries}):
        rows = [r for r in entries if (r[0], r[2]) == (seed, inspector)]
        records = {}
        for line in Path(f"paired_fresh_{inspector}.txt").read_text().splitlines():
            p, k, n, _, _, h, a = line.split()
            records.setdefault(p, {})[k] = list(map(int, (n, h, a)))
        for row in summarize(rows, report(records)["products"]):
            print(seed, inspector, *row)
