"""Audit learned outlines against the same upstream predictions."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_glass_results import runs as prior
from .site_surround_results import audit, fill, read


def compare(original, revised):
    """Compare every proposed mask, including ones suppressed by prior alarms."""

    def dice(row):
        truth, hit, pred = row
        return 200 * hit / (truth + pred) if truth + pred else 0

    a, b = original["learned"], revised["learned"]
    if not a or a.keys() != b.keys():
        raise ValueError("Unmatched proposals")
    return (
        len(a),
        sum(map(dice, a.values())) / len(a),
        sum(map(dice, b.values())) / len(b),
        sum(dice(b[k]) > dice(a[k]) for k in a),
    )


def runs(verbose=False):
    data = read("site_ribbon")
    old = read("site_sweep")
    result = {}
    for seed, (before, metadata) in prior().items():
        if data.keys() != before.keys():
            raise ValueError("Different collections")
        after = {}
        for name, rows in before.items():
            if data[name].keys() != old[name].keys():
                raise ValueError("Different training starts")
            for start, record in data[name].items():
                original = old[name][start]
                if (original is None) != (record is None) or (
                    record is not None
                    and record["learned"].keys() != original["learned"].keys()
                ):
                    raise ValueError("Different alarms")
                if verbose and record is not None and not result:
                    print(
                        name,
                        start,
                        "proposals",
                        compare(original, record),
                        "synthetic",
                        record["control"],
                    )
                revised = fill(rows, record, "learned")
                if start == seed:
                    after[name] = revised
                if verbose and revised != rows:
                    print(
                        seed,
                        start,
                        name,
                        {k: v for k, v in revised.items() if v != rows[k]},
                        flush=True,
                    )
        if verbose:
            for name, group, row in audit(after):
                if name == "all" or after[name] != before[name]:
                    print(seed, name, group, row, flush=True)
        result[seed] = (after, metadata)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
