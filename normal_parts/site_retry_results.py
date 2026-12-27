"""Recount connector repairs alongside all five per-photo records."""

import sys
from pathlib import Path

import cv2 as cv

from .relink_results import replay
from .site_fleck_results import audit, check, read
from .site_fleck_results import runs as prior


def runs(verbose=False):
    links = read("relink")
    base = read("site_retry")
    data = read("site_retry_extent")
    controls = read("bridge")
    result = {}
    for s, (d, a) in prior().items():
        out = replay(d, data[s], controls[s])
        result[s] = (out, a)
        if verbose:
            for label, rows in (
                ("before", d),
                ("prior path", replay(d, links[s], controls[s])),
                (
                    "fixed width without attachment checks",
                    replay(d, data[s], controls[s], "center"),
                ),
                ("recovered", replay(d, base[s], controls[s])),
                ("extended", out),
            ):
                print(
                    s,
                    label,
                    [
                        (n, g, round(score, 4), round(m, 4), x, b)
                        for n, g, (score, m, x, b, ok) in audit(rows)
                        if n == "all" or data[s][n]
                    ],
                )
            print(
                s,
                [
                    (n, k, v)
                    for n, r in out.items()
                    for k, v in r.items()
                    if v != d[n][k]
                ],
            )
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = runs(True)
    if len(sys.argv) > 1:
        check(data, [Path(p) for p in sys.argv[1:]])
