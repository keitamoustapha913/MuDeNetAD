"""Audit proposed extended masks against the earlier five-product predictions."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_fringe_results import audit, read, validate
from .site_zone_results import runs as prior


def extend(rows, record, method):
    if record is None:
        return rows
    if not record[method].keys() <= rows.keys():
        raise ValueError("Different photos")
    out = rows.copy()
    for key, v in record[method].items():
        validate(v, rows[key][0])
        if v[2] > rows[key][2]:
            out[key] = v
    return out


def runs(verbose=False):
    data = read("site_film")
    extra = read("site_film_position")
    if data.keys() != extra.keys() or any(
        (r is None) != (extra[n] is None) for n, r in data.items()
    ):
        raise ValueError("Different landmark eligibility")
    data = {n: (r | extra[n] if r is not None else None) for n, r in data.items()}
    results = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in (
            "42",
            "7",
            "13",
            "31",
            "validation",
            "filtered",
            "peak",
            "repeat",
            "mean",
            "synthetic",
            "position_open",
            "position_repeat_open",
            "position_repeat",
            "matched_open",
            "matched",
            "position",
        ):
            new = {n: extend(r, data[n], tag) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or data[n]) and (
                        g == "structural_anomalies" or tag == "position"
                    ):
                        print(s, tag, n, g, row, flush=True)
            if tag == "position":
                results[s] = (new, a)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
