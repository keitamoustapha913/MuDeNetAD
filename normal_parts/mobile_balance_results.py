"""Audit radial verification, balanced counts and angular novelty separately."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_chroma_results import chroma_rows
from .multi_vacancy_results import annotations

METHODS = ("verify", "identify", "texture", "conflict")


def choose(prev, typed, mode, proposal):
    # Only revisit a surplus if its original typed area is still in use.
    surplus = typed is not None and 0 < prev[1] == typed[1][1] < typed[0][1]
    opts = [prev] * (len(METHODS) + 1)
    if mode == "normal" and surplus:
        opts[1:] = [[0, 0]] * 4
    elif mode == "extra" and surplus:
        opts[2:] = [proposal] * 3
    elif mode == "texture":
        opts[3:] = [proposal] * 2
    elif mode == "conflict" and not prev[1]:
        opts[4] = proposal
    return opts


def extend(base, record, prior):
    rows = {key: (t, [masks[-1]] * 5) for key, (t, masks) in base.items()}
    if record is None:
        return rows
    if (
        not record["images"].keys() <= base.keys()
        or not 0.95 <= record["limits"]["agreement"] <= 1
    ):
        raise ValueError("Invalid inventory validation")
    for key, (mode, t, h, a) in record["images"].items():
        actual, masks = base[key]
        if (
            mode not in ("normal", "extra", "texture", "conflict")
            or t != actual
            or type(h) != int
            or type(a) != int
            or not 0 <= h <= min(t, a)
            or (mode == "normal" and a)
        ):
            raise ValueError("Invalid radial proposal")
        original = prior["images"].get(key)
        typed = original[1] if original is not None else None
        rows[key] = t, choose(masks[-1], typed, mode, [h, a])
    return rows


def balance_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_chroma_results.json").read_text())
    counts = json.loads(Path("normal_parts_mobile_counts_results.json").read_text())[
        str(seed)
    ]
    if not records.keys() == truth.keys() == counts.keys():
        raise ValueError("Product set changed")
    for p, base in chroma_rows(truth, seed, prior):
        record = records[p]
        yield p, extend(base, None if record is None else record[str(seed)], counts[p])


def report(truth, seed, records):
    return summarize_rows(balance_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_balance_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
