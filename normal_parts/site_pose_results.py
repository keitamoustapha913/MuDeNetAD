"""Audit the fixed-site review against archived five-product pixel counts."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_flex_results import runs as prior
from .site_pose import eligible
from .site_surround_results import audit, read


def review(rows, record, method):
    if record is None:
        return rows
    base, new = record["fixed"], record[method]
    if base.keys() != rows.keys() or new.keys() != rows.keys():
        raise ValueError("Different photographs")
    out = rows.copy()
    for k, (t, _, p) in rows.items():
        for area, hit, pred in (base[k], new[k]):
            if area != t or not 0 <= hit <= min(t, pred):
                raise ValueError("Inconsistent pose counts")
        if eligible(p, base[k][2], new[k][2]):
            out[k] = new[k]
    return out


def runs(verbose=False):
    data = read("site_pose")
    result = {}
    for s, (d, a) in prior().items():
        if data.keys() != d.keys():
            raise ValueError("Different collections")
        for method in ("uniform", "lmeds", "learned"):
            new = {
                n: review(
                    r, data[n][s]["original"] if data[n] is not None else None, method
                )
                for n, r in d.items()
            }
            if verbose:
                for n, r in new.items():
                    changes = [
                        (v[1] * sum(d[n][k][::2]) - d[n][k][1] * sum(v[::2]))
                        for k, v in r.items()
                        if v != d[n][k]
                    ]
                    if changes:
                        print(
                            s,
                            method,
                            n,
                            len(changes),
                            "changed counts",
                            sum(v > 0 for v in changes),
                            "improved",
                            sum(v < 0 for v in changes),
                            "worse",
                            flush=True,
                        )
                for n, g, row in audit(new):
                    if n == "all" or d[n] != new[n]:
                        print(s, method, n, g, row, flush=True)
            if method == "learned":
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
