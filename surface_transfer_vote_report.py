"""Replay full pixel agreement and rescore empty warnings against annotations."""

import json
import sys
from pathlib import Path

import numpy as np

from curved_consensus_audit import records
from localization_metrics import load_mask
from material_likelihood_report import reference
from normal_parts.data import read
from normal_parts.live_evaluate import report
from normal_parts.warning_cache import score
from surface_transfer import MODES
from surface_transfer_masks import decode
from surface_transfer_vote import vote


def evaluate(root, rows, expected, controls):
    keys = sorted(expected)
    shape = read(root / "test" / (keys[0] + ".png")).shape[:2]
    predictions = {}
    for product, seed, (size, photos, limits, alerts) in rows:
        if (
            product != root.name
            or seed in predictions
            or tuple(size) != shape
            or photos != keys
            or not alerts.keys() <= expected.keys()
            or len(limits) != len(MODES)
        ):
            raise ValueError("Different evaluation")
        if seed in controls and limits != controls[seed][2][-2]:
            raise ValueError("Cutoffs changed")
        predictions[seed] = alerts
    if len(predictions) != 4:
        raise ValueError("Expected four fits")
    result = {"curves": {}, "mixed": {}}
    for key in keys:
        masks = {}
        for seed, alerts in predictions.items():
            items = alerts.get(key, [None] * len(MODES))
            masks[seed] = [
                decode(v, shape) if v else np.zeros(shape, bool) for v in items
            ]
        choices = {mode: vote(masks, mode == "curves") for mode in result}
        path = root / "test" / (key + ".png")
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        if truth.sum() != expected[key]:
            raise ValueError("Changed annotation")
        for seed, control in controls.items():
            if seed in masks and [score(m, truth) for m in masks[seed]] != [
                r[1] for r in control[2][-1][key]
            ]:
                raise ValueError("Direct masks disagree with control")
        for mode, mask in choices.items():
            if mask.any():
                result[mode][key] = score(mask, truth)
    return result


def compare(root):
    controls = {}
    first = []
    fresh = []
    for s, k in ((42, 11), (7, 23), (13, 37), (29, 53)):
        controls[s] = json.loads(Path(f"surface_transfer_{s}.txt").read_text())
        a, b = map(
            json.loads, Path(f"surface_transfer_masks_{k}.txt").read_text().splitlines()
        )
        if a[1] != k or b[1] != s:
            raise ValueError("Seed mismatch")
        fresh.append(a)
        first.append(b)
    expected = reference()[root.name]
    for label, rows in [("initial", first), ("fresh", fresh)]:
        choices = evaluate(root, rows, expected, controls)
        for mode, updates in {"prior": {}, **choices}.items():
            for seed in (42, 7):
                tables = records(seed)
                for key, value in updates.items():
                    if not tables[root.name][key][2]:
                        tables[root.name][key] = value
                full = report(tables)
                local = report({root.name: tables[root.name]})

                def metrics(r):
                    group = r["all"]["structural_anomalies"]
                    return [
                        round(group[k], 5)
                        for k in ("pooled", "mean", "overlap", "healthy_alarms")
                    ]

                yield [
                    label,
                    mode,
                    seed,
                    updates,
                    metrics(local),
                    metrics(full),
                    full["passed"],
                ]


if __name__ == "__main__":
    for row in compare(Path(sys.argv[1])):
        print(json.dumps(row, allow_nan=False))
