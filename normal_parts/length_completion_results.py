"""Audit masked length completion against previous predictions."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_partners_results import compare as apply_lengths
from .mobile_truncated_results import METHODS as FRAGMENTS
from .multi_vacancy_results import annotations
from .texture_expectation_results import texture_rows

METHODS = ("votes", "continuity", "brightness", "verified", "either", "replacement")


def compare(base, record, seed):
    images = {}
    if record is not None:
        sizes = record["sizes"]
        fit = record[str(seed)]
        limits = fit["limits"]
        images = fit["images"]
        if not (
            len(sizes) >= 2
            and sorted(set(sizes)) == sizes
            and 0 < record["width"] < min(sizes)
            and math.isfinite(max(sizes))
            and fit["count"] >= 2
            and max(12, 0.6 * record["total"]) <= fit["stable"] <= record["total"]
            and len(limits) == 3
            and all(0 <= v < math.inf for v in limits)
            and images.keys() <= base.keys()
        ):
            raise ValueError("Invalid normal completion data")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [prev] * (len(METHODS) + 1)
        if key in images:
            scores, total, pairs = images[key]
            if (
                t != total
                or len(scores) != 3
                or len(pairs) != 2
                or not all(0 <= v < math.inf for v in scores)
            ):
                raise ValueError("Invalid completion evidence")
            for h, a in pairs:
                if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
                    raise ValueError("Invalid completion counts")
            if not prev[1]:
                for j in (0, 1):
                    if scores[j] > limits[j]:
                        opts[j + 1] = pairs[1]
                if scores[2] > limits[2]:
                    opts[3:5] = pairs
                if any(scores[i] > limits[i] for i in (1, 2)):
                    opts[5:] = [pairs[1]] * 2
        rows[key] = (t, opts)
    return rows


def completion_rows(truth, seed, records):
    texture = json.loads(
        Path("normal_parts_texture_expectation_results.json").read_text()
    )
    partners = json.loads(Path("normal_parts_mobile_partners_results.json").read_text())
    fragments = json.loads(
        Path("normal_parts_mobile_truncated_results.json").read_text()
    )
    if not all(r.keys() == truth.keys() for r in (records, partners, fragments)):
        raise ValueError("Product set changed")
    for p, base in texture_rows(truth, seed, texture):
        earlier = apply_lengths(base, partners[p], seed)
        previous = apply_lengths(earlier, fragments[p], seed, methods=FRAGMENTS)
        rows = compare(previous, records[p], seed)
        # Re-evaluate the same downstream stage after swapping out the duplicate rule.
        alternative = compare(base, records[p], seed)
        replaced = apply_lengths(alternative, fragments[p], seed, methods=FRAGMENTS)
        for key, (_, options) in rows.items():
            options[-1] = replaced[key][1][-1]
        yield p, rows


def report(truth, seed, records):
    return summarize_rows(completion_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_length_completion_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
