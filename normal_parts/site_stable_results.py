"""Measure the downstream effect of changing only the shared supervision."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_rebase_results import replace
from .site_ribbon_results import runs as prior
from .site_surround_results import audit, read


def runs(verbose=False):
    data = read("site_stable")
    old = read("site_pose")
    if data.keys() != {n for n, record in old.items() if record is not None}:
        raise ValueError("Different stationary collections")
    result = {}
    for seed, (before, meta) in prior().items():
        after = before.copy()
        for name, records in data.items():
            after[name] = replace(
                before[name],
                old[name][seed],
                {"native": {"stable": records[seed]["native"]}},
                "stable",
            )
        if verbose:
            for name, g, row in audit(after):
                if name in data or name == "all":
                    print(seed, name, g, row, flush=True)
        result[seed] = (after, meta)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
