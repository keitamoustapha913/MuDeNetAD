"""Recount predictions from simulated exchanges and verify earlier outputs."""

import base64
import gzip
import json
from pathlib import Path

from .shared_origin_report import metrics, replay, report
from .shared_origin_report import read as origin


def read(seed):
    base = replay(*origin(seed), "hue", "first")
    cases = {}
    for line in gzip.decompress(
        base64.b64decode(Path(f"shared_blend_{seed}.txt").read_bytes())
    ).splitlines():
        p, s, rows = json.loads(line)
        if p in cases or s != seed or p not in base:
            raise ValueError("Invalid collection")
        cases[p] = rows
        if rows is None:
            continue
        if rows.keys() != base[p].keys():
            raise ValueError("Missing photos")
        for key, (n, opts) in rows.items():
            if [n, *opts.get("base", [0, 0])] != base[p][key] or any(
                not 0 <= h <= min(n, a) or not a for h, a in opts.values()
            ):
                raise ValueError("Inconsistent counts")
    if cases.keys() != base.keys():
        raise ValueError("Missing collection")
    return base, cases


def review(base, cases, name, texture=None, mode="trim"):
    out = replay(base, cases, name, "first")
    for p, r in cases.items():
        if r is None:
            continue
        for k, (n, opts) in r.items():
            if name in opts or texture not in opts:
                continue
            h, a = opts[texture]
            current = out[p][k][2]
            if (mode in ("empty", "both") and current == 0) or (
                mode in ("trim", "both") and current > a
            ):
                out[p][k] = [n, h, a]
    return out


if __name__ == "__main__":
    for seed in (42, 7):
        d = read(seed)
        for prefix in ("soft", "hard"):
            for kind in ("transfer", "net", "both", "calibrated"):
                name = prefix + "_" + kind
                stats = report(replay(*d, name, "first"))
                print(
                    seed,
                    name,
                    metrics(stats["products"]["breakfast_box"]),
                    metrics(stats["all"]),
                )

        for name in ("joint1", "joint5", "joint10", "joint20"):
            stats = report(review(*d, name))
            print(
                seed,
                name,
                metrics(stats["products"]["breakfast_box"]),
                metrics(stats["all"]),
            )
        for texture in ("rough", "grown", "guarded"):
            for mode in ("trim", "empty", "both"):
                stats = report(review(*d, "joint5", texture, mode))
                print(
                    seed,
                    texture,
                    mode,
                    metrics(stats["products"]["breakfast_box"]),
                    metrics(stats["all"]),
                )
