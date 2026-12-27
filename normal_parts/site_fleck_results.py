"""Compare four feature representations on the same empty prediction set."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_fleck import LAYERS
from .site_recover_results import audit, read, validate
from .site_recover_results import runs as prior


def apply(rows, proposals):
    if rows.keys() != proposals.keys():
        raise ValueError("Different photo sets")
    result = rows.copy()
    for k, (truth, _, size) in rows.items():
        validate(rows[k], truth)
        validate(proposals[k], truth)
        if not size:
            result[k] = proposals[k]
    return result


def runs(verbose=False):
    data = read("site_fleck")
    if data.keys() != {n for n, r in read("site_outlier").items() if r}:
        raise ValueError("Different material route")
    result = {}
    for s, (d, a) in prior().items():
        if any(r[s].keys() != LAYERS.keys() for r in data.values()):
            raise ValueError("Missing controls")
        for label in LAYERS:
            new = d.copy()
            for n, r in data.items():
                new[n] = apply(d[n], r[s][label])
            if label == "hidden":
                result[s] = (new, a)
            if verbose:
                print(
                    s,
                    label,
                    [
                        (n, g, round(score, 4), round(m, 4), x, b)
                        for n, g, (score, m, x, b, ok) in audit(new)
                        if n in data or n == "all"
                    ],
                )
                print(
                    s,
                    label,
                    [
                        (n, k, v)
                        for n in data
                        for k, v in new[n].items()
                        if v != d[n][k]
                    ],
                )
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
