"""Audit predicted areas of exterior damage against archived counts."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_rebase_results import runs as prior
from .site_surround_results import audit, read, validate


def review(rows, record, tag):
    if record is None:
        return rows
    if not record[tag].keys() <= rows.keys():
        raise ValueError("Unknown photos")
    out = rows.copy()
    for key, row in record[tag].items():
        original = rows[key]
        validate(row, original[0])
        if row[2] and (not original[2] or row[2] < original[2]):
            out[key] = row
    return out


def runs(verbose=False):
    data = read("site_silhouette")
    results = {}
    for seed, (before, meta) in prior().items():
        if before.keys() != data.keys():
            raise ValueError("Different collections")
        for tag in ("network", "combined", "raw", "transfer", "local", "learned"):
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
