"""Audit predicted missing areas on all grid photos."""

import base64
import gzip
import json
from pathlib import Path

from .shared_face_report import read as face
from .shared_face_report import replay as previous
from .shared_live_report import load, metrics, report


def read(seed):
    base = previous(*face(seed))
    _, routes = load(seed)
    cases = {}
    for line in gzip.decompress(
        base64.b64decode(Path(f"shared_break_{seed}.txt").read_bytes())
    ).splitlines():
        p, s, r = json.loads(line)
        if p in cases or s != seed or (r is not None) != (routes[p] == "array"):
            raise ValueError("Different route")
        cases[p] = r
        if r is None:
            continue
        if r.keys() != base[p].keys():
            raise ValueError("Missing photos")
        for k, (n, opts) in r.items():
            if n != base[p][k][0] or any(
                not 0 <= h <= min(n, a) or not a for h, a in opts.values()
            ):
                raise ValueError("Invalid overlap")
    if cases.keys() != base.keys():
        raise ValueError("Incomplete data")
    return base, cases


def replay(base, cases, name, mode="all"):
    out = {p: r.copy() for p, r in base.items()}
    for p, r in cases.items():
        if r is None:
            continue
        for k, (n, opts) in r.items():
            a = base[p][k][2]
            if name in opts and (
                mode == "all"
                or mode == "empty"
                and not a
                or mode == "trim"
                and a > opts[name][1]
            ):
                out[p][k] = [n, *opts[name]]
    return out


if __name__ == "__main__":
    for s in (42, 7):
        d = read(s)
        for key in ("peak", "total", "area"):
            for t in (25, 50, 75):
                r = report(replay(*d, key + str(t)))
                print(s, key, t, metrics(r["products"]["pushpins"]))
