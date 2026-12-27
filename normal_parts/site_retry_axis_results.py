"""Measure alternative-axis and two-short-part reviews independently."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_panel_results import audit, logical_coverage, read
from .site_panel_results import runs as prior
from .site_rank_results import mobile
from .site_shrink_results import apply


def revise(rows, record, mode):
    if (
        record.keys() != {"retry", "short"}
        or record["retry"].keys() & record["short"].keys()
    ):
        raise ValueError("Invalid or conflicting axis reviews")
    proposals = record["retry"] | record["short"] if mode == "both" else record[mode]
    return apply(rows, proposals)


def verified(rows, record, dense, inventory):
    # Earlier predictions are archived as areas. Never select by ground-truth overlap.
    limit = max(r[0][2] for r in dense["validation"])
    raw = dense["methods"]["length"]
    retry = {
        k: v
        for k, v in record["retry"].items()
        if rows[k][2] == raw[k][2] == inventory[k][1][2]
        and dense["details"][k][0][2] <= limit
    }
    return {"retry": retry, "short": record["short"]}


def runs(verbose=False):
    data = read("site_retry_axis_v2")
    old = read("site_retry_axis")
    dense = read("extent_dense")
    inventory = read("mobile_set")
    base = prior()
    if data.keys() != base.keys():
        raise ValueError("Different training starts")
    routes = mobile()
    result = {}
    for s, (d, a) in base.items():
        if data[s].keys() != routes:
            raise ValueError("Unexpected mobile route")
        for mode in ("first", "unrestricted", "retry", "short", "both"):
            out = d.copy()
            for n, record in data[s].items():
                if mode == "first":
                    out[n] = revise(d[n], old[s][n], "both")
                elif mode == "unrestricted":
                    out[n] = revise(d[n], record, "both")
                else:
                    filtered = verified(d[n], record, dense[n][s], inventory[n][s])
                    out[n] = revise(d[n], filtered, mode)
                if verbose:
                    print(
                        s,
                        mode,
                        n,
                        [(k, d[n][k], v) for k, v in out[n].items() if v != d[n][k]],
                    )
            if verbose:
                print(s, mode, logical_coverage(out))
                for n, g, row in audit(out):
                    if n == "all" or n in routes:
                        print(s, mode, n, g, row, flush=True)
            if mode == "both":
                result[s] = (out, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
