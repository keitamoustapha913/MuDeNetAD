"""Compare competing mobile alignments, keeping unrelated warnings intact."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_rank_results import audit, mobile, read, validate
from .site_rank_results import runs as prior


def apply(rows, record, dense, base, method="protected"):
    lengths = dense["methods"]["length"]
    if any(d.keys() != rows.keys() for d in (record, dense["details"], lengths, base)):
        raise ValueError("Different length photos")
    if method not in ("protected", "plain", "all", "empty"):
        raise ValueError("Unknown control")
    limit = max(v[0][2] for v in dense["validation"])
    out = rows.copy()
    for k, (truth, plain, excluded) in record.items():
        for counts in (
            rows[k],
            lengths[k],
            base[k][1],
            [truth, *plain],
            [truth, *excluded],
        ):
            validate(counts, truth)
        area = rows[k][2]
        eligible = (
            area == lengths[k][2] == base[k][1][2]
            and dense["details"][k][0][2] <= limit
        )
        if area and method != "all" and (method == "empty" or not eligible):
            continue
        proposal = plain if method == "plain" else excluded
        if proposal[1]:
            out[k] = [truth, *proposal]
    return out


def logical_coverage(rows):
    """Count weak outlines separately from complete misses."""
    scores = [
        200 * h / (t + p)
        for group in rows.values()
        for k, (t, h, p) in group.items()
        if k.startswith("logical_anomalies/")
    ]
    return len(scores), sum(x < 50 for x in scores), sum(x > 80 for x in scores)


def runs(verbose=False):
    data = read("site_stem")
    dense, base = read("extent_dense"), read("mobile_set")
    result = {}
    for s, (d, a) in prior().items():
        if data[s].keys() != mobile():
            raise ValueError("Different mobile route")
        for method in (
            ("before", "all", "plain", "empty", "protected")
            if verbose
            else ["protected"]
        ):
            out = d.copy()
            if method != "before":
                for n, r in data[s].items():
                    out[n] = apply(d[n], r, dense[n][s], base[n][s], method)
            if method == "protected":
                result[s] = (out, a)
            if verbose:
                print(
                    s,
                    method,
                    [
                        (n, g, round(score, 4), round(m, 4), x, b)
                        for n, g, (score, m, x, b, ok) in audit(out)
                        if n in data[s] or n == "all"
                    ],
                )
                if method == "protected":
                    print(
                        s, "logical photos, below 50%, above 80%", logical_coverage(out)
                    )
                    for n in data[s]:
                        changed = [
                            k for k, v in out[n].items() if v != d[n][k] and d[n][k][2]
                        ]
                        if any(
                            d[n][k] != dense[n][s]["methods"]["length"][k]
                            or d[n][k] != base[n][s][k][1]
                            for k in changed
                        ):
                            raise ValueError(
                                "Conflicting prior counts for length sources"
                            )
                        print(s, n, len(changed), "nonempty prior counts matched")
                    print(
                        s,
                        [
                            (k, d[n][k], v)
                            for n in data[s]
                            for k, v in out[n].items()
                            if v != d[n][k]
                        ],
                    )
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = runs(True)
    if len(sys.argv) > 1:
        check(data, [Path(p) for p in sys.argv[1:]])
