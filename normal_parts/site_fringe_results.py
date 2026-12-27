"""Audit local damage near recurring detail against the earlier warnings."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_glyph_results import audit, read, validate
from .site_glyph_results import runs as prior


def review(rows, record, mode):
    if record is None:
        return rows
    if (
        not record[mode].keys() <= rows.keys()
        or not record["fixed"].keys() <= record["loose"].keys()
    ):
        raise ValueError("Unknown photos or inconsistent gate")
    out = rows.copy()
    for k, v in record[mode].items():
        validate(v, rows[k][0])
        if v[2] > rows[k][2]:
            out[k] = v
    return out


def runs(verbose=False):
    data = read("site_fringe_edge")
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for mode in ("loose", "fixed", "transfer", "plain" + s, s):
            new = {n: review(r, data[n], mode) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, mode, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or d[n] != new[n]) and (
                        g == "structural_anomalies" or mode == s
                    ):
                        print(s, mode, n, g, row, flush=True)
            if mode == s:
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(x) for x in sys.argv[1:]])
