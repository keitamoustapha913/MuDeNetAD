"""Audit projected outlines and the effect of requiring neural confirmation."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_shrink_results import apply
from .site_spill_results import audit, logical_coverage, read
from .site_spill_results import runs as prior


def replay(rows, record, mode):
    if record is None:
        return rows
    limit, proposals = record
    if not limit or any(v < 0 for v in limit):
        raise ValueError("Invalid width profile")
    if any(proposals["width"].get(k) != v for k, v in proposals["confirmed"].items()):
        raise ValueError("Unexpected confirmed warning")
    return apply(rows, proposals[mode])


def runs(verbose=False):
    data = read("site_double")
    base = prior()
    if data.keys() != base.keys():
        raise ValueError("Different training starts")
    result = {}
    for s, (d, a) in base.items():
        if data[s].keys() != d.keys():
            raise ValueError("Different collections")
        for mode in ("width", "confirmed"):
            new = {n: replay(r, data[s][n], mode) for n, r in d.items()}
            if verbose:
                print(s, mode, logical_coverage(new))
                for n, g, row in audit(new):
                    if n == "all" or data[s][n]:
                        print(s, mode, n, g, row, flush=True)
            if mode == "confirmed":
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
