"""Refine only the masks produced by learned repeated-length decisions."""

import argparse
import json
from pathlib import Path

from .contact_learning_results import contact_rows
from .length_alignment_results import alignment_rows
from .length_completion_results import compare as complete
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .texture_expectation_results import texture_rows

METHODS = ("correlation", "front", "both")


def compare(base, record, seed, eligible):
    rows = {key: (t, [m[-1]] * (len(METHODS) + 1)) for key, (t, m) in base.items()}
    if record is None:
        return rows
    images = record[str(seed)]
    if not images.keys() <= rows.keys():
        raise ValueError("Unknown direction image")
    for key, (total, masks) in images.items():
        t, options = rows[key]
        if total != t or len(masks) != len(METHODS):
            raise ValueError("Invalid direction record")
        for i, pair in enumerate(masks, 1):
            if pair is None:
                continue
            h, a = pair
            if (
                type(h) is not int
                or type(a) is not int
                or not 0 < a <= 640**2
                or not 0 <= h <= min(t, a)
            ):
                raise ValueError("Invalid direction counts")
            if key in eligible:
                if not options[0][1]:
                    raise ValueError("Missing length prediction")
                options[i] = pair
    return rows


def direction_rows(truth, seed, records):
    def archive(name):
        return json.loads(Path(f"normal_parts_{name}_results.json").read_text())

    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    lengths = archive("length_completion")
    eligible = {}
    for p, base in texture_rows(truth, seed, archive("texture_expectation")):
        completed = complete(base, lengths[p], seed)
        eligible[p] = {k for k, (_, m) in completed.items() if not m[0][1] and m[-1][1]}
    for p, aligned in alignment_rows(truth, seed, archive("length_alignment")):
        # The expanded variant replaces only masks smaller than 2/3 of the proposal.
        eligible[p].update(k for k, (_, m) in aligned.items() if m[-1][1] > m[0][1])
    for p, base in contact_rows(truth, seed, archive("contact_learning")):
        yield p, compare(base, records[p], seed, eligible[p])


def report(truth, seed, records):
    return summarize_rows(direction_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_endpoint_direction_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
