"""Recount connector proposals and the previously recorded predictions elsewhere."""

import json
from collections import Counter
from pathlib import Path

from .shared_presence_report import dataset, replay, report, summary


def read(seed):
    base = replay(*dataset(seed), "present")
    cases = {}
    for line in Path(f"shared_span_{seed}.txt").read_text().splitlines():
        p, s, payload = json.loads(line)
        if p in cases or s != seed or p not in base:
            raise ValueError("Invalid collection")
        cases[p] = None
        if payload is None:
            continue
        rows = payload[-1]
        cases[p] = rows
        if rows.keys() != base[p].keys():
            raise ValueError("Missing photos")
        for key, (n, options) in rows.items():
            if n != base[p][key][0] or any(
                not 0 <= h <= min(n, a) or not a for _, h, a in options.values()
            ):
                raise ValueError("Invalid counts")
    if cases.keys() != base.keys():
        raise ValueError("Missing collection")
    return base, cases


def merge(base, cases, name, exclusive=True):
    out = {p: r.copy() for p, r in base.items()}
    for p, rows in cases.items():
        if rows is None:
            continue
        for k, (n, options) in rows.items():
            if name in options or exclusive:
                out[p][k] = [n, *options.get(name, ["clear", 0, 0])[1:]]
    return out


if __name__ == "__main__":
    for seed in (42, 7):
        base, cases = read(seed)
        for name in ("spacing", "position", "shuffle", "normal", "margin", "hidden"):
            for exclusive in (True, False):
                stats = report(merge(base, cases, name, exclusive))
                print(
                    seed,
                    name,
                    exclusive,
                    summary(stats["products"]["splicing_connectors"]),
                    summary(stats["all"]),
                )
        for p, rows in cases.items():
            if rows is None:
                continue
            print(
                p,
                Counter(
                    (k.split("/")[0], v["hidden"][0])
                    for k, (_, v) in rows.items()
                    if "hidden" in v
                ),
            )
