"""Replace the continuity rule and compare learned contact controls."""

import argparse
import json
import math
from pathlib import Path

from .contact_learning import MODES
from .length_continuity_results import continuity_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

METHODS = ("alignment", *MODES)


def valid(scores):
    return len(scores) == len(MODES) and all(math.isfinite(v) for v in scores)


def compare(base, record, seed):
    # Continuity rows start with the pre-rule prediction and end with the rule.
    rows = {key: (t, [m[-1]] + [m[0]] * len(METHODS)) for key, (t, m) in base.items()}
    if record is None:
        return rows
    run = record[str(seed)]
    limits = run["limits"]
    if (
        record["training"] < 12
        or record["components"] < 12
        or record["validation"] < 1
        or not valid(limits)
        or run["targets"] not in ([0, 0], [1, 1])
        or not run["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid contact references")
    for key, (scores, total, hits, area) in run["images"].items():
        t, options = rows[key]
        if (
            not valid(scores)
            or run["targets"] == [0, 0]
            or total != t
            or any(type(v) is not int for v in (total, hits, area))
            or not 0 < area <= 640**2
            or not 0 <= hits <= min(t, area)
        ):
            raise ValueError("Invalid contact counts")
        passes = [v > limit for v, limit in zip(scores, limits, strict=True)]
        if not any(passes):
            raise ValueError("No contact score passed")
        if not options[1][1]:
            for i, passed in enumerate(passes, 2):
                if passed:
                    options[i] = [hits, area]
    return rows


def contact_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_length_continuity_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in continuity_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(contact_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_contact_learning_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
