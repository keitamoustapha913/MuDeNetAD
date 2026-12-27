"""Compare three length checks without using overlaps to choose an alarm."""

import json
import lzma
from collections import Counter

from .five_product_audit import COUNTS, SPLITS
from .logical_scan_results import summarize


def choose(areas, required=3):
    """Use whole profile first, then the original detector if only two agree."""
    if len(areas) != 3 or required not in (2, 3) or min(areas) < 0:
        raise ValueError("Expected three areas and a two- or three-model vote")
    if sum(area > 0 for area in areas) < required:
        return None
    return 1 if areas[1] else 0


def merge(checks, required):
    first = checks[0]
    if len(checks) != 3 or any(c.keys() != first.keys() for c in checks):
        raise ValueError("Incomplete checks")
    result = {}
    for key in first:
        rows = [c[key] for c in checks]
        truth = rows[0][0]
        if any(t != truth or h < 0 or h > min(t, p) for t, h, p in rows):
            raise ValueError("Inconsistent pixel counts")
        index = choose([v[2] for v in rows], required)
        result[key] = [truth, 0, 0] if index is None else rows[index]
    return result


def report():
    runs = []
    for method in ("sets", "profile", "tips"):
        with lzma.open(f"normal_parts_extent_{method}.xz") as f:
            data = json.load(f)
        if data.keys() != COUNTS.keys():
            raise ValueError("Missing categories")
        runs.append(data)
    for name in COUNTS:
        sizes = runs[0][name]["sizes"]
        if any(r[name]["sizes"] != sizes for r in runs):
            raise ValueError("Different populations")
        if len(sizes) != 2:
            continue
        for seed in ("42", "7"):
            checks = [r[name][seed]["rows"]["rival"] for r in runs]
            if Counter(k.split("/")[0] for k in checks[0]) != dict(
                zip(SPLITS, COUNTS[name], strict=True)
            ):
                raise ValueError("Incomplete test images")
            for required in (2, 3):
                yield name, seed, required, merge(checks, required)


if __name__ == "__main__":
    for name, seed, required, rows in report():
        print(name, seed, required, summarize(rows))
