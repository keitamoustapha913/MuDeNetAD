"""Check learned bend decisions and extent on simulated and real damage."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_quorum_results import runs as prior
from .site_shear_results import verify
from .site_surround_results import audit, fill, read


def metrics(row):
    false, true, hit, pred, total = row
    return false, true, 200 * hit / (pred + total)


def runs(verbose=False):
    data = read("site_flex")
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
                original = baseline[n][s]["vote"]
                verify({"base": original, **r[s]}, original)
                if verbose and s == "42":
                    for label, rows in r["probe"].items():
                        print(n, label, {k: metrics(v) for k, v in rows.items()})
        for tag in ("side", "extent", "repeat", "third", "fourth", "both"):
            new = {
                n: fill(r, None if data[n] is None else data[n][s], tag)
                for n, r in d.items()
            }
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                if tag == "both":
                    for n, g, row in audit(new):
                        if n == "all" or new[n] != d[n]:
                            print(s, n, g, row, flush=True)
            if tag == "both":
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
