"""Recount conditional extension predictions and boundary controls."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_insert_report import load, metrics, report
from .shared_insert_report import selected as previous
from .shared_pose_report import apply
from .shared_trace import choose


def data(seed):
    base = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(base64.b64decode(Path(f"shared_trace_{seed}.txt").read_bytes()))
    )
    if seed != s or {k for k, v in load(seed)[1].items() if v == "array"} != {p}:
        raise ValueError("Unexpected archive")
    check(base[p], rows)
    return base, p, rows


def selected(seed):
    return apply(*data(seed), choose)


if __name__ == "__main__":
    for s in (42, 7):
        base, p, rows = data(s)
        for method in ("boundary", "linear", "net"):
            r = report(
                apply(base, p, rows, lambda a, o, method=method: choose(a, o, method))
            )
            print(s, method, metrics(r["products"][p]), metrics(r["all"]))
