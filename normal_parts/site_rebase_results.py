"""Audit alignment changes only where earlier pose predictions remain active."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_pose_results import review
from .site_ribbon_results import runs as prior
from .site_surround_results import audit, read


def replace(rows, old, fresh, tag):
    if old is None and fresh is None:
        return rows
    if old is None or fresh is None:
        raise ValueError("Different stationary collections")
    return review(
        rows,
        {"fixed": old["original"]["learned"], "updated": fresh["native"][tag]},
        "updated",
    )


def runs(verbose=False):
    data = read("site_rebase")
    old = read("site_pose")
    results = {}
    for seed, (before, meta) in prior().items():
        if before.keys() != data.keys() or old.keys() != before.keys():
            raise ValueError("Different collections")
        for tag in (
            "old_raw",
            "old_mean",
            "old_site",
            "new_raw",
            "new_mean",
            "new_site",
        ):
            after = {}
            for name, rows in before.items():
                record = data[name]
                previous = old[name]
                revised = replace(
                    rows,
                    previous[seed] if previous else None,
                    record[seed] if record else None,
                    tag,
                )
                after[name] = revised
                if verbose and revised != rows:
                    changes = [k for k in rows if revised[k] != rows[k]]
                    print(
                        seed,
                        tag,
                        name,
                        len(changes),
                        [k for k in changes if not k.startswith("logical")],
                    )
            if verbose:
                for name, g, row in audit(after):
                    if (name == "all" or after[name] != before[name]) and (
                        tag == "new_site" or g == "logical_anomalies" and name != "all"
                    ):
                        print(seed, tag, name, g, row, flush=True)
            if tag == "new_site":
                results[seed] = (after, meta)
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
