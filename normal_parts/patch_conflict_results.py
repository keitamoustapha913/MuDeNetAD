"""Audit local color conflicts at two distances on earlier empty predictions."""

import argparse
import json
from pathlib import Path

from .detail_scale_results import detail_rows
from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations

METHODS = (
    "difference",
    "difference_guarded",
    "near",
    "far",
    "strongest",
    "agreement",
    "guarded",
)


def load_records(path):
    records = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if len(row) != 1 or records.keys() & row.keys():
            raise ValueError("Expected one unique product per line")
        records.update(row)
    return records


def ratio(reference, key):
    proposal = reference["images"].get(key)
    return proposal[0] / reference["limit"] if proposal else 0.0


def compare(base, record, seed):
    if set(record) != {"2", "6"} or any(set(r) != {"42", "7"} for r in record.values()):
        raise ValueError("Expected both distances and seeds")
    refs = [record[d][str(seed)] for d in ("2", "6")]
    others = [record[d][{42: "7", 7: "42"}[seed]] for d in ("2", "6")]
    if any(not r or r["limit"] <= 0 for r in refs + others):
        raise ValueError("Missing validation reference")
    candidates = [extend(base, r) for r in refs]
    for r in others:
        extend(base, r)
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        options = [c[key][1][-1] for c in candidates]
        ratios = [ratio(r, key) for r in refs]
        joint = [min(v, ratio(r, key)) for v, r in zip(ratios, others)]
        best = options[ratios.index(max(ratios))]
        agreement = options[joint.index(max(joint))] if max(joint) > 1 else prev
        rows[key] = (
            t,
            [prev, *options, best, agreement, best if max(ratios) > 1.5 else prev],
        )
    return rows


def conflict_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_detail_scale_results.json").read_text())
    control = load_records(Path("normal_parts_patch_difference_results.jsonl"))
    if records.keys() != truth.keys() or control.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in detail_rows(truth, seed, prior):
        simple = compare(
            base, {d: {"42": r, "7": r} for d, r in control[p].items()}, seed
        )
        learned = compare(base, records[p], seed)
        for key, (_, masks) in learned.items():
            masks[1:1] = simple[key][1][3::2]
        yield p, learned


def report(truth, seed, records):
    return summarize_rows(conflict_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = load_records(Path("normal_parts_patch_conflict_results.jsonl"))
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
