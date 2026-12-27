"""Measure whether a global shortage replaces an overly broad earlier outline."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_fade_results import audit, read, validate
from .site_fade_results import runs as prior
from .site_stem_results import logical_coverage


def apply(rows, proposals):
    if not proposals.keys() <= rows.keys():
        raise ValueError("Unknown photos")
    out = rows.copy()
    for k, r in proposals.items():
        validate(r, rows[k][0])
        if rows[k][2] and r[2]:
            out[k] = r
    return out


def runs(verbose=False):
    data = read("site_shrink")
    result = {}
    for s, (d, a) in prior().items():
        if data.keys() != d.keys():
            raise ValueError("Different collections")
        for mode in ("area", "quarters", "healthy", "contrast"):
            new = {
                n: apply(r, data[n][s][mode]) if data[n] else r for n, r in d.items()
            }
            if mode == "contrast":
                result[s] = (new, a)
            if verbose:
                print(s, mode, logical_coverage(new), flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or data[n]) and (
                        g == "logical_anomalies" or mode == "contrast"
                    ):
                        print(s, mode, n, g, row, flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
