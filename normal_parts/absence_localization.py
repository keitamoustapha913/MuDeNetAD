"""Measure proposed masks for every single-peak deficit, including false alarms."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .absence import proposals
from .absence_check import collect, compare


def measure(root, records):
    def record(path, model, image, center, mask):
        shape = image.shape[:2]
        projected, visible = proposals(model, image, center, mask)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )

        def counts(m):
            return [int((m & truth).sum()), int(m.sum()), int(truth.sum())]

        records.setdefault(group, {})[path.stem] = {
            "projected": counts(projected),
            "visible": counts(visible),
        }

    return record


def summarize(decisions, counts, recovered=None):
    """Compare equal candidate sets. A rejected mask still incurs missed pixels."""
    rows = {
        name: []
        for name in (
            "projected",
            "visible",
            "baseline",
            "half_odds",
            "shared",
            "held_out",
            "baseline_reject",
            "held_out_reject",
            "held_out_refine",
            "half_odds_refine",
        )
    }
    if recovered is not None:
        rows.update(
            adjacent_only=[],
            adjacent_shared=[],
            adjacent_held_out=[],
            adjacent_half_odds=[],
        )
    for name, groups in counts.items():
        for group, records in groups.items():
            decisions_for_group = decisions[name][group]
            for key, pair in records.items():
                expected, observed = pair["projected"], pair["visible"]
                empty = [0, 0, expected[2]]
                rows["projected"].append(expected)
                rows["visible"].append(observed)
                for method in ("baseline", "half_odds", "shared", "held_out"):
                    missing = key in decisions_for_group[method]
                    rows[method].append(expected if missing else observed)
                if recovered is not None:
                    restored = group + "/" + key in recovered[name]
                    for method in ("held_out", "shared", "half_odds"):
                        missing = key in decisions_for_group[method]
                        result = (
                            expected if missing else (empty if restored else observed)
                        )
                        rows["adjacent_" + method].append(result)
                    rows["adjacent_only"].append(
                        empty if restored else rows["held_out"][-1]
                    )
                eligible = key in decisions_for_group["baseline"]
                absent = key in decisions_for_group["held_out"]
                rows["baseline_reject"].append(expected if eligible else empty)
                rows["held_out_reject"].append(
                    expected if eligible and absent else empty
                )
                for method in ("held_out", "half_odds"):
                    selected = (
                        expected if key in decisions_for_group[method] else observed
                    )
                    rows[method + "_refine"].append(selected if eligible else empty)
    result = {}
    for method, values in rows.items():
        if not values:
            continue
        hits, predicted, foreground = map(sum, zip(*values, strict=True))
        scores = [2 * h / (p + t) for h, p, t in values if t]
        result[method] = {
            "hits": hits,
            "predicted": predicted,
            "foreground": foreground,
            "dice": 2 * hits / (predicted + foreground)
            if predicted + foreground
            else None,
            "mean_defective_dice": float(np.mean(scores)) if scores else None,
            "misses": scores.count(0),
            "good_alarms": sum(int(p > 0 and t == 0) for h, p, t in values),
        }
    return result


def run(roots, seed):
    records = {root.name: {} for root in roots}
    recovered = {root.name: [] for root in roots}
    data = {
        root.name: collect(
            root,
            seed,
            measure=measure(root, records[root.name]),
            recovered=recovered[root.name],
        )
        for root in roots
    }
    decisions = compare(data, seed)
    return {
        "decisions": decisions,
        "counts": records,
        "recovered": recovered,
        "summary": summarize(decisions, records, recovered),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Product folders need distinct names")
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.roots, args.seed)))
