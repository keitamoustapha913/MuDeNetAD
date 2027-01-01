"""Audit conditional surprise and the paired substitution controls."""

import json
from pathlib import Path

import numpy as np

from .shared_lift import NAMES
from .shared_pairs_report import data, fallback
from .shared_totals_report import scores, summary


def read(seed):
    reference, old, _ = data(seed)
    aggregate = np.zeros((2, len(NAMES)), dtype=int)
    rows = {}
    count = 0
    for line in Path(f"shared_lift_{seed}.txt").read_text().splitlines():
        p, s, (n, alerts, correct), images = json.loads(line)
        if p in rows or s != seed or images.keys() != reference[p].keys():
            raise ValueError("Invalid collection")
        if len(alerts) != len(NAMES) or any(
            not 0 <= b <= a <= n for a, b in zip(alerts, correct, strict=True)
        ):
            raise ValueError("Invalid diagnostic")
        for key, (area, options) in images.items():
            if (
                area != reference[p][key][0]
                or not options.keys() <= set(NAMES)
                or any(not 0 <= h <= min(area, a) or not a for h, a in options.values())
            ):
                raise ValueError("Invalid localization")
        rows[p] = images
        count += n
        aggregate += np.array([alerts, correct])
    if rows.keys() != reference.keys() or count != 152:
        raise ValueError("Incomplete coverage")
    return rows, old, aggregate


def controls(seed):
    totals = []
    for line in Path(f"shared_pairs_probe_{seed}.txt").read_text().splitlines():
        p, s, n, swap, replace = json.loads(line)
        if s != seed or abs(replace["site"][2]) > 1e-6 or replace["site"][3]:
            raise ValueError("Position control changed on an identical query")
        totals.append((p, n, swap, replace))
    if len({p for p, *_ in totals}) != 5 or sum(t[1] for t in totals) != 305:
        raise ValueError("Missing validation photos")
    return [
        {
            k: [sum(row[i][k][j] for row in totals) for j in (0, 1, 3)]
            for k in totals[0][i]
        }
        for i in (2, 3)
    ]


if __name__ == "__main__":
    for seed in (42, 7):
        print(seed, controls(seed))
        rows, old, probe = read(seed)
        for i, k in enumerate(NAMES):
            t = fallback(rows, old, k)
            print(
                seed,
                k,
                probe[:, i].tolist(),
                summary(scores(rows, k)["all"]),
                summary(scores(t, "review")["all"]),
            )
