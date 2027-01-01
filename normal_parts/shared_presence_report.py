"""Audit disjoint region counts and replay healthy-only presence alarms."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np

from .shared_cells_report import combine, read, report, summary
from .shared_presence import select


def dataset(seed):
    base = combine(*read(seed), f"{seed}_joint", True)
    cases = {}
    for line in gzip.decompress(
        base64.b64decode(Path("shared_presence.txt").read_bytes())
    ).splitlines():
        p, n, payload = json.loads(line)
        if p in cases or n <= 0 or p not in base:
            raise ValueError("Invalid collection")
        cases[p] = None
        if payload is None:
            continue
        focus, rows = payload[str(seed)]
        cases[p] = rows
        if rows.keys() != base[p].keys():
            raise ValueError("Missing photos")
        for key, (area, counts, core, signals) in rows.items():
            if (
                area != base[p][key][0]
                or len(core) != len(counts)
                or sum(h for h, a in counts) > area
                or any(not 0 <= h <= a for h, a in counts)
            ):
                raise ValueError("Invalid counts")
            if set(signals) != {"plain", "shuffle", "present"} or any(
                np.shape(x) != (len(core), 4) for x in signals.values()
            ):
                raise ValueError("Invalid signals")
            for method, bins in signals.items():
                a = np.asarray(bins)
                if not np.isin(a, [0, 1, 2]).all() or not np.array_equal(
                    a[:, 3], np.where(np.array(focus[method]) > 0.5, a[:, 2], 2)
                ):
                    raise ValueError("Invalid presence decisions")
                signals[method] = (a / 2).tolist()
            rows[key][2] = (2 * np.asarray(core)).tolist()
    if cases.keys() != base.keys():
        raise ValueError("Incomplete coverage")
    return base, cases


def replay(base, cases, method, index=3, factor=0.5, exclusive=True):
    if factor not in (0.5, 1.0):
        raise ValueError("Only archived thresholds available")
    out = {p: r.copy() for p, r in base.items()}
    for p, rows in cases.items():
        if rows is None:
            continue
        for key, (area, counts, core, signals) in rows.items():
            active = select(core, signals, method, index, factor)
            if active.any() or exclusive:
                out[p][key] = [area, *np.asarray(counts)[active].sum(0).tolist()]
    return out


if __name__ == "__main__":
    for seed in (42, 7):
        d = dataset(seed)
        for method in ("core", "plain", "shuffle", "present"):
            for i, factor in (
                [(2, 0.5)]
                if method == "core"
                else [(0, 0.5), (1, 0.5), (2, 0.5), (2, 1.0), (3, 0.5), (3, 1.0)]
            ):
                for exclusive in (True, False):
                    stats = report(replay(*d, method, i, factor, exclusive))
                    print(
                        seed,
                        method,
                        i,
                        factor,
                        exclusive,
                        summary(stats["products"]["breakfast_box"]),
                        summary(stats["all"]),
                    )
