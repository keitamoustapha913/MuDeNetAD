"""Compare aligned surface predictions against the tint review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_finish import select
from .shared_pose_report import apply
from .shared_tint_report import load, metrics, report
from .shared_tint_report import selected as previous


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_finish_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mobile"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def selected(seed):
    return apply(*data(seed), select)


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for method in (
            "distance0",
            "distance1",
            "distance2",
            "net0",
            "net1",
            "net2",
            "selected",
        ):
            d = apply(b, p, r, lambda a, o, m=method: select(a, o, m))
            stats = report(d)
            print(
                s,
                method,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print([(k, v) for k, v in d[p].items() if v != b[p][k]])
