"""Audit surface mask combinations on identical incoming predictions."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_film_results import audit, extend, prior, read


def runs(verbose=False):
    data = read("site_quorum")
    extra = read("site_quorum_extra")
    previous = read("site_film_position")
    if (
        data.keys() != extra.keys()
        or data.keys() != previous.keys()
        or any(
            (r is None) != (extra[n] is None) or (r is None) != (previous[n] is None)
            for n, r in data.items()
        )
    ):
        raise ValueError("Different landmark eligibility")
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for label, record in [("main", data), ("extra", extra)]:
            for method in (
                "mean",
                "42",
                "7",
                "mixedmean",
                "mixed42",
                "mixed7",
                "review7",
                "review42",
                "adaptive7",
                "adaptive42",
            ):
                new = {n: extend(r, record[n], method) for n, r in d.items()}
                if verbose:
                    for n, g, row in audit(new):
                        if (n == "all" or record[n]) and (
                            g == "structural_anomalies" or method == "adaptive42"
                        ):
                            print(s, label, method, n, g, row, flush=True)
                    if method == "adaptive42":
                        for n, r in new.items():
                            old = extend(d[n], previous[n], "position")
                            changes = [(k, v) for k, v in r.items() if old[k] != v]
                            if changes:
                                print(s, label, n, changes, flush=True)
                if label == "main" and method == "adaptive42":
                    results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
