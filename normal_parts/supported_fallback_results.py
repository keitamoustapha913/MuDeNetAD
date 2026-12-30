"""Compare ways to fill empty predictions from two detector histories."""

import argparse
import json
from pathlib import Path

from .inner_contact_results import run
from .logical_scan_results import summarize
from .mobile_pitch_results import pitch_rows
from .multi_vacancy_results import annotations
from .supported_fallback import source

SEEDS = ("42", "7")
METHODS = ("primary", "candidate", "either", "supported", "veto")


def compare(truth, branches):
    if len(branches) != 4 or any(b.keys() != truth.keys() for b in branches):
        raise ValueError("Incomplete coverage")
    rows = {name: {} for name in METHODS}
    changes = {}
    for key, t in truth.items():
        choices = [b[key] for b in branches]
        for total, h, a in choices:
            if (
                total != t
                or type(h) != int
                or type(a) != int
                or not 0 <= h <= min(a, t)
            ):
                raise ValueError("Inconsistent pixel counts")
        areas = [row[2] for row in choices]
        pick = source(*areas)
        primary, _, candidate, _ = choices
        if pick:
            changes[key] = [pick, choices[pick]]
        outputs = (
            primary,
            candidate,
            primary if areas[0] else candidate,
            choices[pick],
            choices[pick] if any(areas[1:]) else [t, 0, 0],
        )
        for method, value in zip(METHODS, outputs, strict=True):
            rows[method][key] = value
    return rows, changes


def audit(truth, prior, current):
    if (
        prior.keys() != truth.keys()
        or set(current) != set(SEEDS)
        or any(row.keys() != truth.keys() for row in current.values())
    ):
        raise ValueError("Product or seed coverage differs")
    report = {}
    for seed, other in (SEEDS, SEEDS[::-1]):
        combined = {m: {} for m in METHODS}
        products = {}
        for p, actual in truth.items():
            branches = (
                prior[p][seed],
                prior[p][other],
                current[seed][p],
                current[other][p],
            )
            rows, changes = compare(actual, branches)
            products[p] = {
                "changes": changes,
                "metrics": {m: summarize(r) for m, r in rows.items()},
            }
            for m, r in rows.items():
                combined[m].update({k + "@" + p: v for k, v in r.items()})
        report[seed] = {
            "products": products,
            "all": {m: summarize(r) for m, r in combined.items()},
        }
    return report


def evaluate(roots):
    truth = annotations(roots)
    records = json.loads(Path("normal_parts_mobile_pitch_results.json").read_text())
    current = {
        seed: {
            p: {k: [t, *opts[-1]] for k, (t, opts) in rows.items()}
            for p, rows in pitch_rows(truth, seed, records)
        }
        for seed in SEEDS
    }
    return audit(truth, run(Path("."), return_rows=True), current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.roots), sort_keys=True, allow_nan=False))
