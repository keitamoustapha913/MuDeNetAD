"""Test whether unusual normal-neighbor distances predict mask reliability."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from .agreement_stability import estimate
from .substance_results import read, summarize


def factors(rows, level, mode):
    if len(rows) != 12:
        raise ValueError("Missing mask evidence")
    nominal = (0.1, 0.01, 0.001)[level]
    result = []
    for row in rows:
        if row is None:
            result.append(1.0)
            continue
        if (
            len(row) != 4
            or not all(type(v) is int for v in row)
            or row != sorted(row, reverse=True)
            or row[0] <= 0
            or row[-1] < 0
        ):
            raise ValueError("Invalid tail counts")
        n = row[0]
        hits = row[level + 1]
        # Smooth by one expected event to limit the influence of tiny regions.
        ratio = (hits + 1) / (n * nominal + 1)
        result.append(np.clip(ratio, 0.25, 4))
    return np.array(result) ** {"favor": 1, "control": -1, "soft": 0.5}[mode]


def evaluate(data, record, groups, level, mode):
    if record["images"].keys() != data.keys():
        raise ValueError("Unpaired photos")
    rows = {
        k: estimate(v, groups, factors(record["images"][k], level, mode))
        for k, v in data.items()
    }
    return [
        summarize({k: v[j].tolist() for k, v in rows.items()})
        for j in range(len(groups))
    ]


if __name__ == "__main__":
    data = read(Path("normal_parts_twelve_votes.json.xz"))
    groups = (
        np.array(list(combinations(range(12), 6)))
        if len(sys.argv) > 1
        else np.arange(12).reshape(2, 6)
    )
    for s in (42, 7, 13):
        record = read(Path(f"normal_parts_rotation_memory_{s}.json.xz"))
        print("retrieved", s, record["retrieved"], record["limits"])
        for level in range(3):
            for mode in ("favor", "soft", "control"):
                reports = evaluate(data, record, groups, level, mode)
                scores = [r["structural_anomalies"]["dice"] for r in reports]
                print(
                    s,
                    level,
                    mode,
                    *np.round([scores[0], scores[-1], np.median(scores)], 3),
                    sum(x > 85 for x in scores),
                    *[r["clean"] for r in (reports[0], reports[-1])],
                )
