"""Measure the effect of replacing warnings when region classifiers agree."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_crowd_results import audit, logical_coverage, read
from .site_crowd_results import runs as prior
from .site_shrink_results import apply
from .site_spill import local


def select(rows, record, extra, seed, mode):
    if record is None:
        return rows
    radii, alternate = extra
    props = alternate if mode.startswith("extra") else record[mode]
    updated = apply(rows, props)
    if mode in ("extra", "consensus"):
        return {
            k: v if local(v[2], radii[seed]) else rows[k] for k, v in updated.items()
        }
    return updated


def runs(verbose=False):
    data = read("site_spill")
    extra = read("site_spill_extra")
    if extra.keys() != {n for n, rec in data.items() if rec is not None}:
        raise ValueError("Different inventory collections")
    result = {}
    for s, (d, a) in prior().items():
        if d.keys() != data.keys():
            raise ValueError("Different product sets")
        for mode in ("either", "extra_unrestricted", "extra", "consensus"):
            new = {
                name: select(r, data[name], extra.get(name), s, mode)
                for name, r in d.items()
            }
            if mode == "consensus":
                result[s] = (new, a)
            if verbose:
                print(s, mode, logical_coverage(new))
                for name, g, row in audit(new):
                    if name == "all" or data[name]:
                        print(s, mode, name, g, row, flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
