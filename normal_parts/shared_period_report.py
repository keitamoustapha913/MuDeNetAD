"""Compare learned and statistical texture evidence against the mobile edge review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_mobile_insert_report import load, metrics, report
from .shared_mobile_insert_report import selected as previous
from .shared_period import select
from .shared_pose_report import apply


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_period_{seed}.txt").read_bytes())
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
        for key in ("net1", "nearest1", "faint1", "ridge1", "selected"):
            policy = (
                select
                if key == "selected"
                else lambda a, o, k=key: k if not a and k in o else None
            )
            d = apply(b, p, r, policy)
            stats = report(d)
            print(
                s,
                key,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print([(k, v) for k, v in d[p].items() if v != b[p][k]])
