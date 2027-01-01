"""Recount missing spans and compare fixed lengths with contextual predictions."""

import base64
import gzip
import json
from pathlib import Path

from .shared_mate import choose
from .shared_zone_report import metrics, report
from .shared_zone_report import selected as previous


def data(seed):
    b = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(base64.b64decode(Path(f"shared_mate_{seed}.txt").read_bytes()))
    )
    if seed != s or p not in b or rows.keys() != b[p].keys():
        raise ValueError("Wrong archive")
    for k, options in rows.items():
        if any(not 0 <= h <= min(b[p][k][0], a) for h, a in options.values()):
            raise ValueError("Invalid counts")
    return b, p, rows


def apply(b, p, rows, method="vacant"):
    d = {k: v.copy() for k, v in b.items()}
    for k, opts in rows.items():
        key = choose(b[p][k][2], opts, method)
        if key is not None:
            d[p][k] = [b[p][k][0], *opts[key]]
    return d


def selected(seed):
    return apply(*data(seed))


if __name__ == "__main__":
    for seed in (42, 7):
        b, p, rows = data(seed)
        for method in ("raw", "short", "long", "empty", "vacant"):
            d = apply(b, p, rows, method)
            stats = report(d)
            print(
                seed,
                method,
                metrics(stats["products"][p]),
                metrics(stats["all"]),
                stats["passed"],
            )
        print("Recovered", [k for k, v in d[p].items() if v[1] and not b[p][k][1]])
