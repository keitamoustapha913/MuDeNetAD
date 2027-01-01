"""Compare section outlines against the strip review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_line_report import load, metrics, report
from .shared_line_report import selected as previous
from .shared_pose_report import apply
from .shared_section import select


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_section_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "span"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def selected(seed):
    return apply(*data(seed), select)


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for key in ("color", "joint", "unguarded", "net", "full", "part", "split"):

            def policy(a, o, method=key):
                if method in ("full", "part", "split"):
                    o = {k: v for k, v in o.items() if k.endswith(method)}
                    method = "net"
                if method == "unguarded":
                    return select(a, o, "net", False)
                return select(a, o, method)

            d = apply(b, p, r, policy)
            stats = report(d)
            print(
                s,
                key,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
