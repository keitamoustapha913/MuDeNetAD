"""Compare candidate selection against the paired opening review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_annulus_report import load, metrics, report
from .shared_annulus_report import selected as previous
from .shared_density_report import check
from .shared_rerank import select


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_rerank_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mobile"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def revise(b, p, r, method="selected", fill=False):
    result = {name: rows.copy() for name, rows in b.items()}
    for k, (n, o) in r.items():
        key = select(
            b[p][k][2], {q: (s, a) for q, (s, _, a) in o.items()}, method, fill
        )
        if key is None:
            continue
        if key.endswith("clear"):
            result[p][k] = [n, 0, 0]
        else:
            result[p][k] = [n, *o[key][1:]]
    return result


def selected(seed):
    return revise(*data(seed))


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for method in ("length", "net", "agree", "selected"):
            for fill in (False, True) if method != "selected" else (False,):
                d = revise(b, p, r, method, fill)
                stats = report(d)
                print(
                    s,
                    method,
                    fill,
                    metrics(stats["products"][p]),
                    metrics(stats["all"]),
                )
                print([k[0] + k[-3:] for k, v in d[p].items() if v != b[p][k]])
