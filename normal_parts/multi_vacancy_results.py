"""Evaluate the vacancy branch alone, counting abstentions as empty predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .data import read
from .multi_vacancy import METHODS
from .role_vacancy_check import GROUPS


def singles(seed):
    def archive(stage):
        return json.loads(Path(f"normal_parts_role_{stage}_results.json").read_text())[
            str(seed)
        ]

    motion = archive("motion")
    context = archive("context")
    endpoint = archive("endpoint")
    texture = archive("texture")
    result = {}
    for product, row in motion.items():
        result[product] = {}
        if row is None:
            continue
        limit = row["limits"]["nearest_travel"]
        for key, (truth, masks) in row["images"].items():
            h, p, score = masks["nearest_travel"]
            for changes in (
                context[product]["changes"],
                endpoint[product],
                texture[product],
            ):
                if key in changes:
                    h, p = changes[key][-1]
            result[product][key] = (truth, h, p) if score < limit else (truth, 0, 0)
    return result


def annotations(roots):
    result = {}
    for root in roots:
        records = {}
        for group in GROUPS:
            paths = sorted((root / "test" / group).glob("*.png"))
            if not paths:
                raise ValueError("Missing test group")
            shape = read(paths[0]).shape[:2]
            for path in paths:
                records[group + "/" + path.stem] = (
                    0
                    if group == "good"
                    else int(load_mask(root, group, path, shape).sum())
                )
        result[root.name] = records
    return result


def combine(truth, single, multiple):
    if (
        single.keys() & multiple.keys()
        or not (single.keys() | multiple.keys()) <= truth.keys()
    ):
        raise ValueError("Duplicate or unknown candidate")
    result = {}
    for key, t in truth.items():
        actual, h, p = single.get(key, (t, 0, 0))
        options = [[h, p]] * (1 + len(METHODS))
        if key in multiple:
            n, actual, pairs = multiple[key]
            if n < 2 or len(pairs) != len(METHODS):
                raise ValueError("Invalid multiple deficit")
            options = [[0, 0], *pairs]
        if t != actual or any(not 0 <= hits <= min(t, area) for hits, area in options):
            raise ValueError("Invalid reference or overlap")
        result[key] = (t, options)
    return result


def metrics(records, group, index):
    dice = []
    total = hits = area = alarms = 0
    for key, (t, options) in records.items():
        category = key.split("/")[0]
        if category not in ("good", group) and group != "combined":
            continue
        h, p = options[index]
        total += t
        hits += h
        area += p
        if category == "good":
            alarms += int(p > 0)
        else:
            dice.append(200 * h / (t + p))
    return {
        "count": len(dice),
        "overlap": int(np.count_nonzero(dice)),
        "healthy_alarms": alarms,
        "mean": float(np.mean(dice)),
        "pooled": 200 * hits / (total + area),
    }


def report(truth, single, multiple):
    if truth.keys() != single.keys() or truth.keys() != multiple.keys():
        raise ValueError("Product set changed")
    all_records = {}
    for product, actual in truth.items():
        records = combine(actual, single[product], multiple[product] or {})
        all_records.update({k + "@" + product: v for k, v in records.items()})
    return {
        group: {
            method: metrics(all_records, group, j)
            for j, method in enumerate(("single", *METHODS))
        }
        for group in ("logical_anomalies", "structural_anomalies", "combined")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_multi_vacancy_results.json").read_text())
    for seed, rows in archive.items():
        print(seed, json.dumps(report(truth, singles(seed), rows), indent=2))
