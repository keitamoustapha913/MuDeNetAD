"""Audit real warning counts and overlap with earlier silent cases."""

import json
from pathlib import Path

import numpy as np

from .shared_pairs import MODES
from .shared_totals_report import budget, scores, summary
from .shared_totals_report import data as totals


def data(seed):
    reference, _ = totals(seed, "transfer")
    rows = {}
    diag = {}
    for line in Path(f"shared_pairs_{seed}.txt").read_text().splitlines():
        p, s, source, trust, loss, images = json.loads(line)
        if p in rows or s != seed or images.keys() != reference[p].keys():
            raise ValueError("Invalid collection")
        if len(source) != 16 or any(
            i == j or j not in range(16) for i, j in enumerate(source)
        ):
            raise ValueError("Self reference or missing pair")
        if (
            len(trust) != 16
            or any(not 0 <= x <= 1 for x in trust)
            or len(loss) != len(MODES)
            or not np.isfinite(loss).all()
        ):
            raise ValueError("Bad calibration")
        for key, (n, pred) in images.items():
            if n != reference[p][key][0] or not pred.keys() <= set(MODES):
                raise ValueError("Invalid target or method")
            if any(not 0 <= h <= min(n, a) or not a for h, a in pred.values()):
                raise ValueError("Invalid overlap")
        rows[p] = images
        diag[p] = (np.mean(trust), loss)
    if rows.keys() != reference.keys():
        raise ValueError("Incomplete coverage")
    return rows, reference, diag


def fallback(rows, reference, method):
    out = {}
    for p, r in rows.items():
        out[p] = {}
        for k, (n, maps) in r.items():
            old = reference[p][k][1].get("intact_support1")
            out[p][k] = [
                n,
                {"review": old}
                if old
                else {"review": maps[method]}
                if method in maps
                else {},
            ]
    return out


if __name__ == "__main__":
    for seed in (42, 7):
        rows, old, diag = data(seed)
        print(seed, "total", summary(scores(old, "intact_support1")["all"]))
        for p, (trust, loss) in diag.items():
            print(p, round(trust, 3), np.round(loss, 5))
        for method in MODES:
            stats = scores(rows, method)
            combined = fallback(rows, old, method)
            print(
                seed,
                method,
                summary(stats["all"]),
                budget(rows, method),
                summary(scores(combined, "review")["all"]),
            )
