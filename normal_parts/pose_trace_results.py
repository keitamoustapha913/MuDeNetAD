"""Compare a learned long-axis decision with the earlier brightness rule."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import pose_pair_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS
from .pose_trace import votes

METHODS = ("brightness", "initial", "reversed", "selected")
KEYS = previous.KEYS


def validate(info):
    if set(info) != KEYS:
        raise ValueError("Missing training seed")
    for item in info.values():
        values = np.asarray([item["loss"], item["accuracy"], item["limits"]])
        if (
            values.shape != (3, 2)
            or not np.isfinite(values).all()
            or item["pairs"] < 1
            or (values[:2] < 0).any()
            or (values[1] > 1).any()
        ):
            raise ValueError("Bad training summary")


def compare(items, original, record, seed, standalone=False):
    old = previous.compare(items, original, seed, standalone)
    if record is None:
        if original is not None:
            raise ValueError("Eligibility changed")
        return {k: (t, [opts[0]] * 5) for k, (t, opts) in old.items()}
    if original is None or record["test"].keys() != items.keys():
        raise ValueError("Changed image set")
    validate(record["fit"])
    rows = {}
    for k, (t, opts) in old.items():
        scores, areas = record["test"][k]
        original_values, original_masks = original["test"][k]
        if scores.keys() != original_values.keys():
            raise ValueError("Pose availability changed")
        flags = {}
        for s, values in scores.items():
            if len(values) != 2 or not np.isfinite(values).all():
                raise ValueError("Bad score")
            flags[s] = votes(values, record["fit"][s])
        if areas.keys() != {s for s, v in flags.items() if any(v)}:
            raise ValueError("Wrong alarm decision")
        for s, (n, h, a) in areas.items():
            if t != n or not 0 <= h <= min(t, a) or not 0 <= a <= 640**2:
                raise ValueError("Invalid area")
            if s in original_masks and original_masks[s][-1] != [n, h, a]:
                raise ValueError("Outline changed")
        prior = opts[0]
        learned = [prior] * 3
        if not prior[1] and flags.keys() == KEYS:
            for i in range(3):
                if all(v[i] for v in flags.values()):
                    learned[i] = areas[str(seed)][1:]
        rows[k] = (t, [prior, opts[-1], *learned])
    return rows


def evaluate(base, original, records, seed, standalone=False):
    if base.keys() != records.keys() or base.keys() != original.keys():
        raise ValueError("Changed products")
    rows = (
        (p, compare(items, original[p], records[p], seed, standalone))
        for p, items in base.items()
    )
    return summarize_rows(rows, METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    original = json.loads(Path("normal_parts_pose_pair_results.json").read_text())
    for seed in SEEDS:
        base = previous.baseline(truth, seed)
        for tag in ("results", "inverted"):
            records = json.loads(
                Path(f"normal_parts_pose_trace_{tag}.json").read_text()
            )
            for standalone in (True, False):
                print(
                    json.dumps(
                        [
                            seed,
                            tag,
                            standalone,
                            evaluate(base, original, records, seed, standalone),
                        ]
                    )
                )
