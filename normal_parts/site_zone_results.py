"""Measure score fusion, pixel agreement and learned extent on blank predictions."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_surround_results import audit, fill, prior, read


def runs(verbose=False):
    data = read("site_zone")
    old = read("site_trust")
    if data.keys() != old.keys() or any(
        (r is None) != (old[n] is None) for n, r in data.items()
    ):
        raise ValueError("Different component collections")
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in (
            "omit0",
            "omit1",
            "omit2",
            "omit3",
            "mean",
            "intersection",
            "fixed",
            "7",
            "42",
        ):
            new = {n: fill(r, data[n], tag) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    previous = fill(d[n], old[n], "agreement")
                    changes = [(k, v) for k, v in r.items() if v != previous[k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or data[n]) and (
                        g == "structural_anomalies" or tag == "intersection"
                    ):
                        print(s, tag, n, g, row, flush=True)
            if tag == "intersection":
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
