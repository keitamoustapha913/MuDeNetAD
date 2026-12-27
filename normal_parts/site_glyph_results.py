"""Audit shared missing-detail localization and held-out classifier controls."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_manifold_results import audit, read, validate
from .site_manifold_results import runs as prior


def fill(rows, record, mode):
    if record is None:
        return rows
    if not record[mode].keys() <= rows.keys():
        raise ValueError("Unknown photos")
    if (
        mode != "direct"
        and not mode.startswith("uncapped")
        and any(record["uncapped" + mode].get(k) != v for k, v in record[mode].items())
    ):
        raise ValueError("Confidence cutoff changed mask")
    out = rows.copy()
    for k, v in record[mode].items():
        validate(v, rows[k][0])
        if not rows[k][2]:
            out[k] = v
    return out


def runs(verbose=False):
    data = read("site_glyph_full")
    result = {}
    for s, (d, a) in prior().items():
        if data.keys() != d.keys():
            raise ValueError("Different collections")
        for mode in ("direct", "transfer" + s, "uncapped" + s, s):
            new = {n: fill(r, data[n], mode) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, mode, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or new[n] != d[n]) and (
                        g == "structural_anomalies" or mode == s
                    ):
                        print(s, mode, n, g, row, flush=True)
            if mode == s:
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
