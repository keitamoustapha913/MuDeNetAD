"""Audit predictions from healthy neighborhoods on previously blank photos."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_fringe_results import audit, read, validate
from .site_fringe_results import runs as prior


def fill(rows, record, tag):
    if record is None:
        return rows
    if not record[tag].keys() <= rows.keys():
        raise ValueError("Different photographs")
    out = rows.copy()
    for key, v in record[tag].items():
        validate(v, rows[key][0])
        if not rows[key][2]:
            out[key] = v
    return out


def runs(verbose=False):
    data = read("site_surround")
    result = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in (
            "average",
            "average_open",
            "primary_open",
            "repeat_open",
            "repeat",
            "primary",
        ):
            new = {n: fill(r, data[n], tag) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, tag, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or d[n] != new[n]) and (
                        g == "structural_anomalies" or tag == "primary"
                    ):
                        print(s, tag, n, g, row, flush=True)
            if tag == "primary":
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(x) for x in sys.argv[1:]])
