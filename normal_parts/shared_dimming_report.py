"""Compare local dimming against the section review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_dimming import select
from .shared_pose_report import apply
from .shared_section_report import load, metrics, report
from .shared_section_report import selected as previous


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_dimming_{seed}.txt").read_bytes())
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
        for method in ("net", "relative", "selected"):
            d = apply(b, p, r, lambda a, o, method=method: select(a, o, method))
            stats = report(d)
            print(s, method, metrics(stats["products"][p]), metrics(stats["all"]))
        print([(k, v) for k, v in d[p].items() if v != b[p][k]])
