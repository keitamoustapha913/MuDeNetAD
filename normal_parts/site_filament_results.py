"""Recount sparse line proposals only where all earlier stages abstained."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_glaze_results import audit, read
from .site_glaze_results import runs as prior
from .site_recover_results import validate
from .site_route import candidate


def apply(rows, proposals):
    if not proposals.keys() <= rows.keys():
        raise ValueError("Unknown photos")
    out = rows.copy()
    for k, counts in proposals.items():
        validate(counts, rows[k][0])
        if not rows[k][2]:
            out[k] = counts
    return out


def runs(verbose=False):
    data = read("site_filament")
    routes = {
        n: candidate(
            r[0]["separation"], r[0].get("validation", 0), r[0].get("stable", 0)
        )
        for n, r in read("site_set").items()
    }
    results = {}
    for s, (d, a) in prior().items():
        if data.keys() != d.keys():
            raise ValueError("Different product sets")
        raw = {n: apply(rows, data[n][s]) for n, rows in d.items()}
        new = {n: r if routes[n] == "spatial" else d[n] for n, r in raw.items()}
        if verbose:
            print(
                "excluded",
                s,
                [
                    (n, k, v)
                    for n, r in raw.items()
                    for k, v in r.items()
                    if v != new[n][k]
                ],
            )
        if verbose:
            print(
                s,
                [
                    (n, k, v)
                    for n, r in new.items()
                    for k, v in r.items()
                    if v != d[n][k]
                ],
            )
            for n, g, row in audit(new):
                if n == "all" or d[n] != new[n]:
                    print(s, n, g, row, flush=True)
        results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
