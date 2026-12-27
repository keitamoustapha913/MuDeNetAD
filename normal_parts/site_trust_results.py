"""Replace the previous landmark cutoff and audit the full prediction table."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_surround_results import audit, fill, prior, read


def validate_routes(data, baseline):
    if data.keys() != baseline.keys():
        raise ValueError("Different collections")
    for n, r in data.items():
        b = baseline[n]
        if (r is None) != (b is None):
            raise ValueError("Different landmark eligibility")
        if r is None:
            continue
        for tag in ("primary", "repeat"):
            for name in (tag, tag + "_score", "agreement"):
                for k, (truth, h, p) in r[name].items():
                    t0, h0, p0 = b[tag + "_open"][k]
                    if truth != t0 or h > h0 or p - h > p0 - h0:
                        raise ValueError("Unsupported component pixels")


def runs(verbose=False):
    data = read("site_trust")
    old = read("site_surround")
    validate_routes(data, old)
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in ("primary_score", "repeat_score", "agreement", "repeat", "primary"):
            new = {n: fill(r, data[n], tag) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    previous = fill(d[n], old[n], "primary")
                    changes = [(k, v) for k, v in r.items() if v != previous[k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or data[n]) and (
                        g == "structural_anomalies" or tag == "agreement"
                    ):
                        print(s, tag, n, g, row, flush=True)
            if tag == "agreement":
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
