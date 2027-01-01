"""Recount adjacent material masks and compare reciprocal evidence with uncertainty."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_patchwork_report import load, metrics, report
from .shared_patchwork_report import selected as previous
from .shared_pose_report import apply
from .shared_scatter import select


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_scatter_{seed}.txt").read_bytes())
        )
    )
    if s != seed or {k for k, v in load(seed)[1].items() if v == "mixture"} != {p}:
        raise ValueError("Wrong archive")
    check(b[p], rows)
    return b, p, rows


def selected(seed):
    return apply(*data(seed), select)


if __name__ == "__main__":
    for s in (42, 7):
        b, p, r = data(s)
        for rule, method in [
            ("spread", "50"),
            ("trim", "50"),
            ("reciprocal", "whole"),
            ("reciprocal", "25"),
            ("reciprocal", "75"),
            ("reciprocal", "50"),
        ]:
            d = apply(b, p, r, lambda a, o, m=method, t=rule: select(a, o, m, t))
            stats = report(d)
            print(s, rule, method, metrics(stats["products"][p]), metrics(stats["all"]))
        print("Changes", [(k, v) for k, v in d[p].items() if v != b[p][k]])
