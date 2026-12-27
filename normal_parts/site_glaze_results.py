"""Only supplement empty predictions on the learned material route."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_fleck_results import apply
from .site_stem_results import audit, read
from .site_stem_results import runs as prior


def runs(verbose=False):
    data = read("site_glaze")
    if data.keys() != {n for n, r in read("site_outlier").items() if r}:
        raise ValueError("Different material route")
    result = {}
    for s, (d, a) in prior().items():
        new = d.copy()
        for n, r in data.items():
            new[n] = apply(d[n], r[s])
            if verbose:
                print(
                    s,
                    n,
                    [(k, v) for k, v in new[n].items() if v != d[n][k]],
                    flush=True,
                )
        result[s] = (new, a)
        if verbose:
            for n, g, row in audit(new):
                if n in data or n == "all":
                    print(s, n, g, row, flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
