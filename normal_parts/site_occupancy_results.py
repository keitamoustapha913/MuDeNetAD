"""Audit predicted areas of neural occupancy against archived counts."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_excess_results import review
from .site_silhouette_results import runs as prior
from .site_surround_results import audit, read


def runs(verbose=False):
    data = read("site_occupancy")
    results = {}
    for seed, (before, meta) in prior().items():
        if before.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in ("wide", "learned"):
            after = {}
            for name, rows in before.items():
                after[name] = review(rows, data[name][seed], tag)
                if verbose and after[name] != rows:
                    print(
                        seed,
                        tag,
                        name,
                        {k: v for k, v in after[name].items() if v != rows[k]},
                    )
            if verbose:
                for name, g, row in audit(after):
                    if (name == "all" or after[name] != before[name]) and (
                        tag == "learned"
                        or g == "structural_anomalies"
                        and name != "all"
                    ):
                        print(seed, tag, name, g, row, flush=True)
            if tag == "learned":
                results[seed] = (after, meta)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
