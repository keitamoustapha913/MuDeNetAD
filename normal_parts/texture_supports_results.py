"""Recount connector surface predictions with anchor detection trained from texture."""

import argparse
import json
from pathlib import Path

from .change_support_results import support_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .path_palette_results import METHODS, compare
from .straight_detail_results import path_rows


def validate(record):
    count = record["count"]
    votes = record["votes"]
    if (
        type(count) is not int
        or count < 1
        or len(votes) != 2
        or any(type(v) is not int or v < 0 for v in votes)
        or sum(votes) > count
    ):
        raise ValueError("Invalid pair votes")
    result = record.get("result")
    if result is not None and (
        max(votes) * 2 <= count or votes.index(max(votes)) != result["turns"]
    ):
        raise ValueError("Invalid orientation")
    return result


def texture_rows(truth, seed, records):
    straight = json.loads(Path("normal_parts_straight_detail_results.json").read_text())
    old = json.loads(Path("normal_parts_path_palette_results.json").read_text())
    other = json.loads(Path("normal_parts_change_support_results.json").read_text())
    if not records.keys() == old.keys() == other.keys() == truth.keys():
        raise ValueError("Product set changed")
    current = dict(support_rows(truth, seed))
    for p, base in path_rows(truth, seed, straight):
        result = validate(records[p][str(seed)])
        if result is None and old[p] is None:
            yield p, {k: (t, [m[-1]] * 3) for k, (t, m) in current[p].items()}
        else:
            if other[p] is not None:
                raise ValueError("Both surface stages active, need joint evaluation")
            yield p, compare(base, current[p], result, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_texture_supports_results.json").read_text())
    for seed in (42, 7):
        result = summarize_rows(texture_rows(truth, seed, records), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
