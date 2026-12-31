"""Audit validation decisions and replay alternative mixtures of simulated edits."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import outline_utility as utility
from . import remaining_regions_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

MODES = ("cut", "indent", "paste", "tint")
METHODS = (
    "all_regions",
    "first_half",
    "second_half",
    *("omit_" + m for m in MODES),
    "validation",
)


def decisions(stats, n):
    means = np.asarray(stats["mean"])
    groups = np.asarray(stats["by_mode"])
    runs = np.asarray(stats["by_seed"])
    photos = np.asarray(stats["by_photo"])
    if (
        means.shape != (2,)
        or groups.shape != (4, 2)
        or runs.shape != (len(utility.SEEDS),)
        or photos.shape != (n,)
        or not n
        or not ((groups >= 0) & (groups <= 100)).all()
        or not (np.abs(runs) <= 100).all()
        or not (np.abs(photos) <= 100).all()
    ):
        raise ValueError("Invalid simulation results")
    if not np.allclose(groups.mean(0), means) or not np.allclose(
        [photos.mean(), runs.mean()], means[1] - means[0]
    ):
        raise ValueError("Inconsistent simulation means")
    gain = np.diff(groups, axis=1).ravel()
    return [
        True,
        *(a.mean() > 0 for a in np.split(runs, 2)),
        *(np.delete(gain, i).mean() > 0 for i in range(4)),
        utility.accept(stats),
    ]


def audit(records, control, counts):
    if not records.keys() == control.keys() == counts.keys():
        raise ValueError("Changed product sets")
    policies = {}
    for p, item in records.items():
        # This archive has one unselected region per product. Aggregated peak
        # records cannot replay subsets when multiple regions are competing.
        if (
            len(item["validation"]) != 1
            or control[p] is None
            or len(control[p]["limits"]) != 1
        ):
            raise ValueError("Need one candidate region per product for this replay")
        policies[p] = decisions(item["validation"][0], counts[p])
        if item["selected"] != (control[p] if policies[p][-1] else None):
            raise ValueError("Changed selection or predictions")
    return policies


def report(truth, policies, control, seed):
    earlier = json.loads(Path("normal_parts_rough_refinement_results.json").read_text())
    rows = []
    for p, items in previous.previous.product_rows(truth, earlier, seed):
        data = previous.compare(items, control[p])
        result = {}
        for k, (n, opts) in data.items():
            result[k] = (
                n,
                [opts[0], *(opts[-1] if use else opts[0] for use in policies[p])],
            )
        rows.append((p, result))
    return summarize_rows(rows, METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    truth = annotations(roots)
    control = json.loads(
        Path("normal_parts_remaining_regions_control.json").read_text()
    )
    records = json.loads(Path("normal_parts_outline_utility_results.json").read_text())
    policies = audit(
        records,
        control,
        {r.name: len(list(r.glob("validation/good/*.png"))) for r in roots},
    )
    for s in SEEDS:
        print(json.dumps([s, report(truth, policies, control, s)]))
