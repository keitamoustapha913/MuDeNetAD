"""Audit per-location comparisons against the pose review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_live_report import metrics, report
from .shared_pose import choose as pose_choice
from .shared_pose_report import apply, archive, selected


def baseline(seed):
    old = selected(seed)
    return apply(old, *archive(seed, True, old), pose_choice)


def read(seed):
    base = baseline(seed)
    rows = {}
    for line in Path(f"shared_site_code_{seed}.txt").read_text().splitlines():
        p, s, r = json.loads(gzip.decompress(base64.b64decode(line)))
        if s != seed or p in rows:
            raise ValueError("Unexpected product or seed")
        check(base[p], r)
        rows[p] = r
    if rows.keys() != base.keys():
        raise ValueError("Missing product")
    return base, rows


def replay(base, rows, policy):
    result = base
    for p, r in rows.items():
        result = apply(result, p, r, policy)
    return result


def option(j, pct, ratio=1):
    key = f"{j}_{pct}"
    return lambda prior, opts: (
        key if not prior and opts.get(key, (0, 0))[0] > ratio else None
    )


def tips(seed, base):
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_site_tip_{seed}.txt").read_bytes())
        )
    )
    if s != seed:
        raise ValueError("Wrong seed")
    check(base[p], rows)
    return p, rows


def combined(seed):
    from .shared_live_report import load
    from .shared_site_tip import choose

    base = baseline(seed)
    p, rows = tips(seed, base)
    if {name for name, route in load(seed)[1].items() if route == "array"} != {p}:
        raise ValueError("Unexpected route")
    return apply(base, p, rows, choose)


if __name__ == "__main__":
    for seed in (42, 7):
        base, rows = read(seed)
        for j in (1, 4, 7):
            stats = report(replay(base, rows, option(j, 55)))
            print(seed, "camera", j, stats["passed"], metrics(stats["all"]))
        p, r = tips(seed, base)
        for k in ("0_4", "1_4", "2_0", "2_2", "2_4"):
            stats = report(apply(base, p, r, option(*k.split("_"), 0)))
            print(seed, k, metrics(stats["products"][p]))
        stats = report(combined(seed))
        print(
            seed,
            "selected",
            stats["passed"],
            metrics(stats["all"]),
            metrics(stats["products"][p]),
        )
