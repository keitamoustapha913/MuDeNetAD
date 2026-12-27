"""Measure dark spot recovery after tray alignment."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_pose_results import runs as prior
from .site_surround_results import audit, fill, read


def runs(verbose=False):
    data = read("site_pit_review")
    result = {}
    for seed, (before, metadata) in prior().items():
        if data.keys() != before.keys():
            raise ValueError("Different collections")
        for tag in ("random", "focused", "unguarded", "both", "pair", "review"):
            after = {}
            for name, rows in before.items():
                record = data[name]
                after[name] = fill(rows, None if record is None else record[seed], tag)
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
            if tag == "review":
                result[seed] = (after, metadata)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
