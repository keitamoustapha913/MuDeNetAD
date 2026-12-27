"""Audit local appearance checks for the two ends of a connection."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_basin_results import runs as prior
from .site_surround_results import audit, fill, read


def runs(verbose=False):
    data = read("site_tab")
    result = {}
    for seed, (before, metadata) in prior().items():
        if data.keys() != before.keys():
            raise ValueError("Different collections")
        for tag in ("all", "stable", "network", "combined"):
            after = {}
            for name, rows in before.items():
                record = data[name][seed]
                after[name] = fill(rows, record, tag)
                if verbose and rows != after[name]:
                    print(
                        seed,
                        tag,
                        name,
                        {k: v for k, v in after[name].items() if v != rows[k]},
                    )
            if verbose:
                for name, group, row in audit(after):
                    if name == "all" or after[name] != before[name]:
                        print(seed, tag, name, group, row, flush=True)
            if tag == "combined":
                result[seed] = (after, metadata)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
