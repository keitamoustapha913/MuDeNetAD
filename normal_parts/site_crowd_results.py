"""Audit the cost of accepting an extra center without checking appearance."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_shrink_results import audit, logical_coverage, read, validate
from .site_shrink_results import runs as prior


def apply(rows, record, mode="verified"):
    if record is None:
        return rows
    area, methods = record
    if (
        area <= 0
        or not methods["count"].keys() <= rows.keys()
        or not methods["verified"].items() <= methods["count"].items()
    ):
        raise ValueError("Inconsistent component sets")
    out = rows.copy()
    for key, counts in methods[mode].items():
        t, _, size = rows[key]
        validate(counts, t)
        if 0 < size < area:
            out[key] = counts
    return out


def runs(verbose=False):
    data = read("site_crowd")
    result = {}
    for s, (d, a) in prior().items():
        if d.keys() != data[s].keys():
            raise ValueError("Different product sets")
        for mode in ("count", "verified"):
            new = {name: apply(r, data[s][name], mode) for name, r in d.items()}
            if mode == "verified":
                result[s] = (new, a)
            if verbose:
                print(s, mode, logical_coverage(new))
                for name, g, row in audit(new):
                    if name == "all" or data[s][name]:
                        print(s, mode, name, g, row, flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
