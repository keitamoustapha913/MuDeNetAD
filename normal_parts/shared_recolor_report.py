"""Measure silhouette transfer separately from the healthy trace fit."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_pose_report import apply
from .shared_recolor import choose
from .shared_trace_report import load, metrics, report
from .shared_trace_report import selected as previous


def data(seed):
    base = previous(seed)
    p, rows = json.loads(
        gzip.decompress(base64.b64decode(Path("shared_recolor.txt").read_bytes()))
    )
    if {k for k, v in load(seed)[1].items() if v == "array"} != {p}:
        raise ValueError("Unexpected archive")
    check(base[p], rows)
    return base, p, rows


def selected(seed):
    return apply(*data(seed), choose)


def sensitivity(base, current, draws=10000):
    """Resample damaged photographs in pairs to show sensitivity to case mix."""
    import numpy as np

    keys = sorted(k for k in current if k.startswith("structural_anomalies/"))
    counts = np.array(
        [[rows[k] for k in keys] for rows in (base, current)], dtype=np.int64
    )
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=draws)
    n, h, a = (weights @ counts).transpose(2, 0, 1)
    old, new = 200 * h / (n + a)
    return (
        np.percentile(new, [2.5, 97.5]),
        np.percentile(new - old, [2.5, 97.5]),
        float((new > 85).mean()),
    )


if __name__ == "__main__":
    for s in (42, 7):
        base, p, rows = data(s)
        for method in ("union", "full", "guided", "blend", "thick"):
            r = report(
                apply(base, p, rows, lambda a, o, method=method: choose(a, o, method))
            )
            print(s, method, metrics(r["products"][p]), metrics(r["all"]))
        print(
            "Case mix sensitivity",
            sensitivity(base[p], apply(base, p, rows, choose)[p]),
        )
