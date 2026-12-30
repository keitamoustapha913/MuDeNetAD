"""Recount color and contrast proposals only where prior predictions were empty."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_expand_results import expand_rows
from .mobile_ridge_results import extend as nested_rows
from .multi_vacancy_results import annotations

METHODS = ("strong", "weak", "margin", "interruption")


def extend(base, record):
    # Reuse the nested hull checks. The interruption need not contain the hull.
    images = record["images"]
    if record["limit"] != 1 or record["examples"] < 1 or len(record["levels"]) != 3:
        raise ValueError("Invalid normal color reference")
    nested = {k: [s, t, pairs[:2]] for k, (s, t, pairs) in images.items()}
    rows = nested_rows(base, {"limit": 1, "images": nested})
    for key, (t, masks) in rows.items():
        masks.extend([masks[0], masks[0]])
        if key not in images:
            continue
        score, _, (strong, _, gap) = images[key]
        h, a = gap
        if type(h) != int or type(a) != int or not 0 <= h <= min(t, a):
            raise ValueError("Invalid interruption count")
        if not masks[0][1] and score > 1.1:
            masks[-2:] = [strong, gap]
    return rows


def dominance_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_expand_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in expand_rows(truth, seed, prior):
        yield p, extend(base, records[p])


def report(truth, seed, records):
    return summarize_rows(dominance_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_texture_dominance_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
