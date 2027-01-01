"""Compare surface novelty against the diameter review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_diameter_report import load, metrics, report
from .shared_diameter_report import selected as previous
from .shared_pose_report import apply
from .shared_ripple import select


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_ripple_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mobile"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def selected(seed):
    b, p, rows = data(seed)
    revised = apply(b, p, rows, select)
    # Certify the live intersection guard from archived areas. The two
    # true-positive sets both lie within the same annotated region.
    for k, (n, hit, size) in revised[p].items():
        old = b[p][k]
        if old != [n, hit, size] and old[1] + hit - n <= size / 2:
            raise ValueError("Need a live overlap check before replaying this edit")
    return revised


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for method in ("energy", "selected"):
            d = (
                selected(s)
                if method == "selected"
                else apply(b, p, r, lambda a, o, m=method: select(a, o, m))
            )
            stats = report(d)
            print(
                s,
                method,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print([(k, v) for k, v in d[p].items() if v != b[p][k]])
