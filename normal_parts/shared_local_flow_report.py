"""Audit conditional flow counts against the shared inspector."""

import base64
import gzip
import json
from pathlib import Path

from .shared_blend_report import read as blend
from .shared_blend_report import review
from .shared_live_report import metrics, report
from .shared_local_flow import supported


def read(seed):
    base = review(*blend(seed), "joint5", "rough", "empty")
    cases = {}
    for line in gzip.decompress(
        base64.b64decode(Path(f"shared_local_flow_{seed}.txt").read_bytes())
    ).splitlines():
        p, s, rows = json.loads(line)
        if p in cases or s != seed or p not in base or rows.keys() != base[p].keys():
            raise ValueError("Invalid photo coverage")
        for k, (n, opts) in rows.items():
            if n != base[p][k][0] or any(
                a <= 0 or not 0 <= h <= min(n, a) for h, a in opts.values()
            ):
                raise ValueError("Inconsistent counts")
        cases[p] = rows
    if cases.keys() != base.keys():
        raise ValueError("Missing collection")
    return base, cases


def replay(base, cases, name, trim=False):
    out = {p: r.copy() for p, r in base.items()}
    for p, r in cases.items():
        for k, (n, opts) in r.items():
            area = base[p][k][2]
            if name in opts and (not area or trim and area > opts[name][1]):
                out[p][k] = [n, *opts[name]]
    return out


def selected(base, cases):
    filtered = {}
    for p, r in cases.items():
        filtered[p] = {}
        for k, (n, opts) in r.items():
            keep = supported({name: a for name, (_, a) in opts.items()})
            filtered[p][k] = (n, opts if keep else {})
    return replay(base, filtered, "05")


if __name__ == "__main__":
    for seed in (42, 7):
        data = read(seed)
        chosen = report(selected(*data))
        print(seed, "selected", chosen["passed"], metrics(chosen["all"]))
        for p, row in chosen["products"].items():
            print(seed, p, metrics(row))
        for trim in (False, True):
            for i in range(3):
                for f in (2, 5, 8):
                    name = f"{i}{f}"
                    r = report(replay(*data, name, trim))
                    print(seed, name, trim, r["passed"], metrics(r["all"]))
