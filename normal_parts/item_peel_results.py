"""Recount surface loss only on previously unmarked photographs."""

import argparse
import json
from pathlib import Path

from . import panel_displacement_results as prior
from .item_indent_results import combine
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def product_rows(truth, records, seed):
    if records.keys() != truth.keys():
        raise ValueError("Unexpected products")
    inputs = prior.product_rows(
        truth,
        json.loads(Path("normal_parts_panel_displacement_results.json").read_text()),
        seed,
    )
    return {
        p: combine(items, None if records[p] is None else records[p][0])
        for p, items in inputs.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_item_peel_results.json").read_text())
    for seed in SEEDS:
        data = product_rows(truth, records, seed)
        changes = [
            (p, k, n, b)
            for p, items in data.items()
            for k, (n, (a, b)) in items.items()
            if a != b
        ]
        print(json.dumps([seed, changes, summarize_rows(data.items(), ("peel",))]))
