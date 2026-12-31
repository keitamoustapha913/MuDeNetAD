"""Recount curved split training after the color-based path experiment."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .path_palette_results import palette_rows
from .surface_indent_results import apply_run

METHODS = ("neural", "neural_wide", "texture", "texture_wide")


def compare(base, record, seed):
    rows = {k: (t, [m[-1]] * (1 + len(METHODS))) for k, (t, m) in base.items()}
    if record is not None:
        apply_run(rows, record[str(seed)], 1)
    return rows


def slit_rows(truth, seed, records):
    previous = json.loads(Path("normal_parts_path_palette_results.json").read_text())
    reference = json.loads(Path("normal_parts_surface_indent_results.json").read_text())
    if records.keys() != truth.keys() or records.keys() != reference.keys():
        raise ValueError("Product set changed")
    for p, base in palette_rows(truth, seed, previous):
        if (reference[p] is None) != (records[p] is None):
            raise ValueError("Material eligibility changed")
        yield p, compare(base, records[p], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_surface_slit_results.json").read_text())
    for seed in (42, 7):
        result = summarize_rows(slit_rows(truth, seed, records), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
