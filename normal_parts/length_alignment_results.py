"""Audit aligned part predictions against prior pixel counts."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .material_transition_results import transition_rows
from .multi_vacancy_results import annotations

METHODS = ("alignment", "template", "neural", "expanded")


def valid_scores(scores):
    return len(scores) == 3 and all(0 <= v <= 1 for v in scores)


def compare(base, record, seed):
    rows = {k: (t, [m[-1]] * (1 + len(METHODS))) for k, (t, m) in base.items()}
    if record is None:
        return rows
    sizes, inventory = record["sizes"], record["inventory"]
    r = record[str(seed)]
    limits = r["limits"]
    if (
        len(sizes) < 2
        or sorted(set(sizes)) != sizes
        or not math.isfinite(sizes[-1])
        or not 0 < record["width"] < sizes[0]
        or len(inventory) < 2
        or any(type(i) is not int or i not in range(len(sizes)) for i in inventory)
        or not valid_scores(limits)
        or not r["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid alignment references")
    for key, (scores, total, hits, area) in r["images"].items():
        t, options = rows[key]
        if (
            total != t
            or not valid_scores(scores)
            or any(type(v) is not int for v in (total, hits, area))
            or not 0 < area <= 640**2
            or not 0 <= hits <= min(t, area)
        ):
            raise ValueError("Invalid alignment measurement")
        passes = [s > limit for s, limit in zip(scores, limits, strict=True)]
        if not any(passes):
            raise ValueError("Candidate below all cutoffs")
        previous = options[0][1]
        if not previous:
            for i, passed in enumerate(passes, 1):
                if passed:
                    options[i] = [hits, area]
        if passes[-1] and 3 * previous < 2 * area:
            options[-1] = [hits, area]
    return rows


def alignment_rows(truth, seed, records):
    prior = json.loads(
        Path("normal_parts_material_transition_results.json").read_text()
    )
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in transition_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(alignment_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_length_alignment_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
