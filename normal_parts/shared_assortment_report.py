"""Compare assortment consistency against the remainder review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_remainder_report import load, metrics, report
from .shared_remainder_report import selected as previous


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_assortment_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mixture"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def revise(b, p, r, method="net"):
    from .shared_assortment import clear

    result = {name: rows.copy() for name, rows in b.items()}
    for k, (n, o) in r.items():
        if clear(b[p][k][2], {q: (s, a) for q, (s, _, a) in o.items()}, method):
            result[p][k] = [n, 0, 0]
    return result


def selected(seed):
    return revise(*data(seed))


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for k, (n, o) in r.items():
            if b[p][k][2] and any(a == b[p][k][2] for _, _, a in o.values()):
                print(k, [round(v[0], 3) for v in o.values()])
        for method in ("independent", "joint", "net"):
            d = revise(b, p, r, method)
            stats = report(d)
            print(
                s,
                method,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
