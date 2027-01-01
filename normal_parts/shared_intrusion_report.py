"""Recount intrusion candidates against the current five-product inspector."""

import base64
import gzip
import json
from pathlib import Path

from .shared_cell_detail_report import read as cells
from .shared_cell_detail_report import selected
from .shared_live_report import metrics, report


def read(seed):
    base = selected(seed, cells(seed))
    records = {}
    for line in gzip.decompress(
        base64.b64decode(Path("shared_intrusion.txt").read_bytes())
    ).splitlines():
        p, eligible, rows = json.loads(line)
        if p in records or p not in base or rows.keys() != base[p].keys():
            raise ValueError("Unexpected collection")
        for k, (n, opts) in rows.items():
            if n != base[p][k][0] or any(
                not 0 <= h <= min(n, a) or not a for h, a in opts.values()
            ):
                raise ValueError("Invalid counts")
        records[p] = (seed in eligible, rows)
    if base.keys() != records.keys():
        raise ValueError("Incomplete coverage")
    return base, records, seed


def replay(base, records, seed, material=None, background=None, empty=False):
    out = {p: r.copy() for p, r in base.items()}
    for p, (eligible, rows) in records.items():
        for k, (n, opts) in rows.items():
            if empty and base[p][k][2]:
                continue
            for key in (str(background) + str(seed), material):
                if key in opts:
                    out[p][k] = [n, *opts[key]]
                    break
    return out


def combine(base, records, seed):
    from .shared_intrusion import choose

    out = {p: r.copy() for p, r in base.items()}
    for p, (eligible, rows) in records.items():
        for k, (n, opts) in rows.items():
            proposals = opts.copy()
            if "net" + str(seed) in opts:
                proposals["net"] = opts["net" + str(seed)]
            key = choose(
                {name: a for name, (_, a) in proposals.items()}, base[p][k][2], eligible
            )
            if key:
                out[p][k] = [n, *proposals[key]]
    return out


if __name__ == "__main__":
    for s in (42, 7):
        d = read(s)
        print("eligible", [p for p, (eligible, _) in d[1].items() if eligible])
        for method in (
            "fine1",
            "fine3",
            "fine5",
            "coarse1",
            "coarse3",
            "coarse5",
            "net",
            "depth",
        ):
            for empty in (False, True):
                stats = report(replay(*d, method, method, empty))
                print(
                    s,
                    method,
                    empty,
                    stats["passed"],
                    metrics(stats["products"]["screw_bag"]),
                    metrics(stats["all"]),
                )

        chosen = report(combine(*d))
        print(s, "combined", chosen["passed"], metrics(chosen["all"]))
        for p, r in chosen["products"].items():
            print(p, metrics(r))
