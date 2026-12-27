"""Compare neural and nearest example predictions of opposite boundaries."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_double_results import audit, logical_coverage, read
from .site_double_results import runs as prior
from .site_shrink_results import apply


def replay(rows, record, mode):
    if record is None:
        return rows
    scores, proposals = record
    if proposals["nearest"].keys() != proposals["neural"].keys():
        raise ValueError("Different proposed photos")
    if any(not 0 <= hits <= total for hits, total in scores.values()):
        raise ValueError("Invalid validation counts")
    return apply(rows, proposals[mode])


def runs(verbose=False):
    data = read("site_flank")
    base = prior()
    if data.keys() != base.keys():
        raise ValueError("Different training starts")
    result = {}
    for s, (d, a) in base.items():
        if data[s].keys() != d.keys():
            raise ValueError("Different collections")
        for mode in ("nearest", "neural"):
            new = {n: replay(r, data[s][n], mode) for n, r in d.items()}
            if verbose:
                print(s, mode, logical_coverage(new))
                for n, g, row in audit(new):
                    if n == "all" or data[s][n]:
                        print(s, mode, n, g, row, flush=True)
            if mode == "neural":
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
