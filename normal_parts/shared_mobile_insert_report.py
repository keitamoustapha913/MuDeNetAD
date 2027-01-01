"""Compare inventory-conditioned additions with the previous mobile predictions."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_mobile_edges import select
from .shared_pose_report import apply
from .shared_scatter_report import load, metrics, report
from .shared_scatter_report import selected as previous


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_mobile_insert_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mobile"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    q, t, extra = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_mobile_edges_{seed}.txt").read_bytes())
        )
    )
    if (q, t) != (p, s):
        raise ValueError("Unexpected edge archive")
    check(b[p], extra)
    for k, (_, opts) in rows.items():
        opts.update(extra[k][1])
    return b, p, rows


def selected(seed):
    return apply(*data(seed), select)


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for label, policy in (
            ("copy", lambda a, o: "free2_0" if not a and "free2_0" in o else None),
            ("copy_all", lambda a, o: "any2_0" if "any2_0" in o else None),
            ("ends", lambda a, o: select(a, o, None)),
            ("circle", lambda a, o: select(a, o, "circle", False)),
            ("contour", lambda a, o: select(a, o, "contour", False)),
            ("selected", select),
        ):
            d = apply(b, p, r, policy)
            stats = report(d)
            print(
                s,
                label,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print([(k[-3:], v, b[p][k]) for k, v in d[p].items() if v != b[p][k]])
