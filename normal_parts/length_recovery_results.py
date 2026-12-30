"""Replace the paired fragment rule and independently retain the earlier control."""

import argparse
import json
import math
from pathlib import Path

from .length_completion_results import compare as complete
from .material_regions_results import summarize_rows
from .mobile_partners_results import compare as apply_lengths
from .mobile_truncated_results import METHODS as FRAGMENTS
from .multi_vacancy_results import annotations
from .texture_expectation_results import texture_rows

METHODS = ("raw", "position", "inventory")


def compare(base, previous, record, seed):
    images = {}
    if record is not None:
        sizes = record["sizes"]
        fit = record[str(seed)]
        limit = fit["limit"]
        images = fit["images"]
        if not (
            len(sizes) >= 2
            and sorted(set(sizes)) == sizes
            and 0 < record["width"] < min(sizes)
            and math.isfinite(max(sizes))
            and fit["count"] >= 2
            and max(12, 0.6 * record["total"]) <= fit["stable"] <= record["total"]
            and 0 <= limit < math.inf
            and images.keys() <= base.keys()
        ):
            raise ValueError("Invalid normal inventory")
    rows = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        opts = [previous[key][1][-1], prev, prev, prev]
        if key in images:
            score, total, pairs, seen, expected = images[key]
            if not (
                limit < score < math.inf
                and t == total
                and len(pairs) == len(METHODS)
                and len(seen) == len(expected) == len(sizes)
                and all(type(v) == int and v >= 0 for v in seen)
                and all(0 <= v < math.inf for v in expected)
            ):
                raise ValueError("Invalid recovery evidence")
            for h, a in pairs:
                if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
                    raise ValueError("Invalid recovered pixels")
            if not prev[1]:
                opts[1:] = pairs
        rows[key] = (t, opts)
    return rows


def recovery_rows(truth, seed, records):
    texture = json.loads(
        Path("normal_parts_texture_expectation_results.json").read_text()
    )
    lengths = json.loads(
        Path("normal_parts_length_completion_results.json").read_text()
    )
    fragments = json.loads(
        Path("normal_parts_mobile_truncated_results.json").read_text()
    )
    if not all(r.keys() == truth.keys() for r in (records, lengths, fragments)):
        raise ValueError("Product set changed")
    for p, base in texture_rows(truth, seed, texture):
        completed = complete(base, lengths[p], seed)
        previous = apply_lengths(completed, fragments[p], seed, methods=FRAGMENTS)
        yield p, compare(completed, previous, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(recovery_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_length_recovery_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
