"""Compare location-free support against the edge review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_fray_report import load, metrics, report
from .shared_fray_report import selected as previous
from .shared_portable import reject


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_portable_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mobile"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def revise(b, p, r, method="selected"):
    result = {name: rows.copy() for name, rows in b.items()}
    for k, (n, o) in r.items():
        if reject(b[p][k][2], {q: (s, a) for q, (s, _, a) in o.items()}, method):
            if [n, *o["raw"][1:]] != b[p][k]:
                raise ValueError("Ambiguous warning")
            result[p][k] = [n, 0, 0]
    return result


def selected(seed):
    return revise(*data(seed))


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for method in ("all", "raw", "medium", "wide", "strict", "selected"):
            d = revise(b, p, r, method)
            stats = report(d)
            print(
                s,
                method,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print([(k, v) for k, v in d[p].items() if v != b[p][k]])
