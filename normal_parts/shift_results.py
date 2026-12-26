"""Audit whether translation stability on good photos or on the current photo predicts reliability."""

import json
import lzma
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from .agreement_stability import estimate
from .independent_results import SEEDS, brief
from .proposal_bound import counts
from .substance_results import read, summarize


def validate(row):
    a, b, c = row
    if not all(type(v) is int for v in row) or not 0 <= c <= min(a, b):
        raise ValueError("Impossible shift overlap")


def stability(row):
    a, b, c = row
    return (c + 1) / (a + b - c + 1)


def normal_rates(rows):
    a, b, c = np.array(rows).T
    return np.array(
        [
            np.count_nonzero(a),
            np.count_nonzero(b),
            a.sum(),
            b.sum(),
            (a + b - 2 * c).sum(),
        ],
        float,
    )


def weights(data, reference):
    if data.keys() != {str(s) for s in SEEDS}:
        raise ValueError("Incomplete fits")
    arrays = [data[str(s)] for s in SEEDS]
    for v in arrays:
        if len(v["normal"]) != 60 or v["images"].keys() != reference.keys():
            raise ValueError("Incomplete photographs")
        for row in (*v["normal"], *v["images"].values()):
            validate(row)
    rates = np.stack([normal_rates(v["normal"]) for v in arrays])
    # Each fit gets an absolute weight. No other group's predictions enter
    # either its validation statistic or the test-time stability score.
    result = {
        name: {}
        for name in (
            "vote",
            "alarms",
            "shift_alarms",
            "area",
            "shift_area",
            "change",
            "local",
            "joint",
            "reverse",
        )
    }
    normal = 1 / np.sqrt(1 + rates)
    for k, item in reference.items():
        rows = [v["images"][k] for v in arrays]
        if not np.array_equal(counts(item)[2], [r[0] for r in rows]):
            raise ValueError("Different original areas")
        local = np.array([0.1 + 0.9 * stability(r) for r in rows])
        for name, value in zip(
            result,
            (np.ones(12), *normal.T, local, local * normal[:, 1], 1 / local),
            strict=True,
        ):
            result[name][k] = value
    return rates, result


def evaluate(data, reference):
    rates, variants = weights(data, reference)
    groups = np.array(list(combinations(range(12), 6)))
    for i, seed in enumerate(SEEDS):
        rows = {}
        for k, item in reference.items():
            t, h, p = counts(item)
            rows[k] = [int(t), int(h[i]), int(p[i])]
        print(seed, rates[i].astype(int).tolist(), brief(summarize(rows)))
    for name, modifiers in variants.items():
        rows = {k: estimate(v, groups, modifiers[k]) for k, v in reference.items()}
        reports = [
            summarize({k: v[j].tolist() for k, v in rows.items()})
            for j in range(len(groups))
        ]
        print(name, brief(reports[0]), brief(reports[-1]))
        for metric in ("logical_anomalies", "structural_anomalies", "combined"):
            scores = [r[metric] for r in reports]
            print(
                metric,
                round(float(np.median([r["dice"] for r in scores])), 4),
                sum(r["passed"] for r in scores),
            )


if __name__ == "__main__":
    path = Path("normal_parts_shift_probe.json.xz")
    if len(sys.argv) > 1:
        data = {str(s): read(Path(sys.argv[1]) / f"shift_{s}.json.xz") for s in SEEDS}
    else:
        data = read(path)
    evaluate(data, read(Path("normal_parts_twelve_votes.json.xz")))
    if len(sys.argv) > 1:
        with lzma.open(path, "xt") as f:
            json.dump(data, f)
