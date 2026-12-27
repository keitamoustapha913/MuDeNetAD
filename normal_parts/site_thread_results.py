"""Replace hand-picked line filters and routing with shared context scoring."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_filament_results import apply
from .site_glaze_results import audit, read
from .site_glaze_results import runs as prior


def merge(rows, record, method):
    if rows.keys() != record.keys():
        raise ValueError("Different product sets")
    return {name: apply(items, record[name][method]) for name, items in rows.items()}


def runs(verbose=False):
    data = read("site_thread")
    results = {}
    for s, (d, a) in prior().items():
        for method in ("single", "no_context", "transfer", "pooled"):
            new = merge(d, data[s], method)
            if method == "pooled":
                results[s] = (new, a)
            if verbose:
                print(
                    s,
                    method,
                    [
                        (n, k, v)
                        for n, r in new.items()
                        for k, v in r.items()
                        if v != d[n][k]
                    ],
                )
                for n, g, row in audit(new):
                    if n == "all" or (method == "pooled" and d[n] != new[n]):
                        print(s, n, g, row, flush=True)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
