"""Compare simulated deformation with the original gap outlines."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_quorum_results import runs as prior
from .site_surround_results import audit, fill, read


def verify(rows, original):
    if rows["base"] != original:
        raise ValueError("Different original gap masks")
    for changes in rows.values():
        if changes.keys() != original.keys():
            raise ValueError("Changed alarm set")
        for key, (t, h, p) in changes.items():
            area, hit, pred = original[key]
            if t != area or h < hit or p < pred or h - hit > p - pred:
                raise ValueError("Not a mask extension")


def runs(verbose=False):
    data = read("site_shear_confirmed")
    baseline = read("site_notch")
    if baseline.keys() != data.keys():
        raise ValueError("Different collections")
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for n, r in data.items():
            if (r is None) != (baseline[n] is None):
                raise ValueError("Different routes")
            if r is not None:
                verify(r[s], baseline[n][s]["vote"])
        for tag in ("base", "single", "pair", "repeat", "independent", "confirmed"):
            new = {
                n: fill(r, None if data[n] is None else data[n][s], tag)
                for n, r in d.items()
            }
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                if tag == "confirmed":
                    for n, g, row in audit(new):
                        if n == "all" or new[n] != d[n]:
                            print(s, n, g, row, flush=True)
            if tag == "confirmed":
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
