"""Audit interrupted lengths against prior pixel counts."""

import argparse
import json
from pathlib import Path

from .length_alignment_results import alignment_rows
from .length_continuity import calibrate
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

METHODS = ("maximum", "unique", "margin")


def compare(base, record):
    rows = {k: (t, [m[-1]] * (1 + len(METHODS))) for k, (t, m) in base.items()}
    if record is None:
        return rows
    scores = record["scores"]
    if (
        len(scores) < 12
        or not all(-255 <= v <= 255 for v in scores)
        or not record["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid continuity calibration")
    cutoff, limit = calibrate(scores)
    core, cols, sides = record["region"]
    if (
        not core
        or not cols
        or not sides
        or set(core) & set(sides)
        or any(i not in range(17) for i in core + sides)
        or any(i not in range(60) for i in cols)
    ):
        raise ValueError("Invalid continuity support")
    for key, (score, n, total, hits, area) in record["images"].items():
        t, options = rows[key]
        if (
            not cutoff < score <= 255
            or total != t
            or n < 2
            or any(type(v) is not int for v in (n, total, hits, area))
            or not 0 < area <= 640**2
            or not 0 <= hits <= min(t, area)
        ):
            raise ValueError("Invalid continuity candidate")
        if options[0][1]:
            continue
        options[1] = [hits, area]
        if score > limit:
            options[3] = [hits, area]
            if n == 2:
                options[2] = [hits, area]
    return rows


def continuity_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_length_alignment_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in alignment_rows(truth, seed, prior):
        yield p, compare(base, records[p])


def report(truth, seed, records):
    return summarize_rows(continuity_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_length_continuity_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
