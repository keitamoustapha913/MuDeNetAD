"""Compare component classifiers and motion allowances."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_flank_results import audit, logical_coverage, read
from .site_flank_results import runs as prior
from .site_panel import separated
from .site_shrink_results import apply


def replay(rows, record, seed, mode, limits=None):
    if record is None:
        return rows
    centers, proposals = record
    if len(centers) < 2 or any(len(c) != 4 for c in centers):
        raise ValueError("Invalid normal components")
    if mode == "size":
        return apply(rows, proposals["size"]["95"])
    current = proposals[seed]
    if any(v.keys() != current["95"].keys() for v in current.values()):
        raise ValueError("Motion allowance changed photo set")
    if mode == "unrestricted":
        return apply(rows, current["95"])
    if limits is None or seed not in limits:
        raise ValueError("Missing validation limits")
    if not separated(centers, limits[seed]):
        return rows
    return apply(rows, current[mode])


def runs(verbose=False):
    data = read("site_panel")
    limits = read("site_panel_limits")
    if set(limits) != {n for n, v in data.items() if v is not None}:
        raise ValueError("Different component collections")
    base = prior()
    if set(base) != {"42", "7"}:
        raise ValueError("Different training starts")
    result = {}
    for s, (d, a) in base.items():
        if data.keys() != d.keys():
            raise ValueError("Different collections")
        for mode in ("size", "unrestricted", "tight", "99", "95"):
            new = {n: replay(r, data[n], s, mode, limits.get(n)) for n, r in d.items()}
            if verbose:
                print(s, mode, logical_coverage(new))
                for n, g, row in audit(new):
                    if n == "all" or data[n]:
                        print(s, mode, n, g, row, flush=True)
            if mode == "95":
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
