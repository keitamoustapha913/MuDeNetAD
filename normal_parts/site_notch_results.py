"""Audit short breaks at several angular separations against the previous stage."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_notch import SPANS
from .site_quorum_results import runs as prior
from .site_surround_results import audit, fill, read


def runs(verbose=False):
    data = read("site_notch")
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in [*map(str, SPANS), "vote"]:
            new = {
                n: fill(r, None if data[n] is None else data[n][s], tag)
                for n, r in d.items()
            }
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                if tag == "vote":
                    for n, g, row in audit(new):
                        if n == "all" or new[n] != d[n]:
                            print(s, n, g, row, flush=True)
            if tag == "vote":
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
