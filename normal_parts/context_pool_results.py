"""Audit unchanged proposals and compare image decisions on identical masks."""

import argparse
import json
import math
from pathlib import Path

from .context_pool import NAMES
from .logical_scan_results import summarize
from .read_report import read_report
from .set_context_check import auc


def check_scores(scores, peak):
    if (
        len(scores) != len(NAMES)
        or scores[0] != peak
        or not all(map(math.isfinite, scores))
    ):
        raise ValueError("Invalid scores or changed peak")
    if any(not 0 <= scores[i] <= scores[i + 4] + 1e-4 for i in (1, 2, 3)):
        raise ValueError("Window exceeds unconstrained average")


def audit(record, old, seed):
    weights = record["weights"]
    if (
        len(weights) != 8
        or not all(0 <= w <= 1 for w in weights)
        or not math.isclose(sum(weights), 1, abs_tol=1e-6)
    ):
        raise ValueError("Invalid mixing weights")
    name = seed + "_plain"
    for scores, peak in zip(record["validation"], old["validation"][name], strict=True):
        check_scores(scores, peak)
    for split in ("stress", "images"):
        if record[split].keys() != old[split].keys():
            raise ValueError("Missing photographs")
        for key, (t, h, p, scores) in record[split].items():
            truth, maps = old[split][key]
            if [t, h, p] != [truth, *maps[name][-2:]]:
                raise ValueError("Different proposal")
            check_scores(scores, maps[name][0])


def measure(record, column):
    limit = max(row[column] for row in record["validation"])
    rows = {}
    clean = []
    logical = []
    retained = 0
    missed = 0
    for key, (t, h, p, scores) in record["images"].items():
        score = scores[column]
        accepted = score > limit
        rows[key] = [t, h, p] if accepted else [t, 0, 0]
        if key.startswith("good/"):
            clean.append(score)
        elif key.startswith("logical_anomalies/"):
            logical.append(score)
            retained += accepted
            missed += int(not accepted and 2 * h >= 0.5 * (t + p))
    # Retrospective comparison at equal clean alarm budgets, never used for inference.
    clean.sort(reverse=True)
    diagnostic = {}
    for budget in (0, 1):
        if len(clean) > budget:
            diagnostic[str(budget)] = (
                100
                * sum(
                    2 * h / (t + p)
                    for key, (t, h, p, s) in record["images"].items()
                    if key.startswith("logical_anomalies/")
                    and s[column] > clean[budget]
                )
                / len(logical)
            )
    stress = record["stress"].values()
    return {
        "diagnostic": diagnostic,
        "limit": limit,
        "metrics": summarize(rows),
        "accepted": retained,
        "lost_half": missed,
        "auc": 100 * auc(clean, logical),
        "synthetic": 100
        * sum(2 * h / (t + p) for t, h, p, s in stress if s[column] > limit)
        / len(stress),
    }


def aggregate(items):
    def weighted(group):
        metrics = [r["metrics"][group] for r in items]
        return sum(m["mean"] * m["defects"] for m in metrics) / sum(
            m["defects"] for m in metrics
        )

    return {
        "fixed_clean": {
            str(budget): sum(
                r["diagnostic"][str(budget)]
                * r["metrics"]["logical_anomalies"]["defects"]
                for r in items
            )
            / sum(r["metrics"]["logical_anomalies"]["defects"] for r in items)
            for budget in (0, 1)
        },
        "macro_auc": sum(r["auc"] for r in items) / len(items),
        "logical": weighted("logical_anomalies"),
        "structural": weighted("structural_anomalies"),
        "clean": sum(r["metrics"]["clean"] for r in items),
        "accepted": sum(r["accepted"] for r in items),
        "lost_half": sum(r["lost_half"] for r in items),
        "macro_synthetic": sum(r["synthetic"] for r in items) / len(items),
    }


def run(root, archive):
    old = json.loads((root / "normal_parts_context_repair_results.json").read_text())
    data = read_report(archive)
    if data.keys() != old.keys() or any(v.keys() != {"42", "7"} for v in data.values()):
        raise ValueError("Missing products or seeds")
    results = {}
    for seed in ("42", "7"):
        for product, v in data.items():
            audit(v[seed], old[product], seed)
        results[seed] = {}
        for i, name in enumerate(NAMES):
            products = {k: measure(v[seed], i) for k, v in data.items()}
            results[seed][name] = {
                "products": products,
                "summary": aggregate(products.values()),
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_context_pool_results.json.xz"),
    )
    print(json.dumps(run(Path("."), parser.parse_args().archive), allow_nan=False))
