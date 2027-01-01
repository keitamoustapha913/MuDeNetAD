"""Audit refinements while preserving unchanged predictions for all other cases."""

import base64
import gzip
import json
from pathlib import Path

from .shared_outline_report import load, metrics, report
from .shared_outline_report import selected as previous


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_opening_{seed}.txt").read_bytes())
        )
    )
    if (
        s != seed
        or {k for k, v in load(seed)[1].items() if v == "mobile"} != {p}
        or rows.keys() != b[p].keys()
    ):
        raise ValueError("Wrong archive")
    for k, options in rows.items():
        n = b[p][k][0]
        if any(not 0 <= h <= min(n, a) for h, a in options.values()):
            raise ValueError("Invalid overlap")
    return b, p, rows


def apply(b, p, rows, method):
    d = {k: v.copy() for k, v in b.items()}
    for k, opts in rows.items():
        if method in opts:
            d[p][k] = [b[p][k][0], *opts[method]]
    return d


def selected(seed):
    return apply(*data(seed), "selected")


if __name__ == "__main__":
    for seed in (42, 7):
        b, p, rows = data(seed)
        for method in (
            "prior",
            "raw",
            "net",
            "spread",
            "extra",
            "unrestricted",
            "control",
            "selected",
        ):
            d = apply(b, p, rows, method)
            stats = report(d)
            print(
                seed,
                method,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print([(k, v) for k, v in d[p].items() if v != b[p][k]])
