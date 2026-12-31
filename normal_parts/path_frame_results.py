"""Audit the live attachment control and replay alternative path outlines."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .path_frame import METHODS
from .texture_occupancy_results import using_partners
from .texture_partner_results import replace
from .texture_supports_results import texture_rows


def substitute(reference, reports, method):
    if reference.keys() != reports.keys() or method not in METHODS:
        raise ValueError("Invalid path experiment")
    result = deepcopy(reference)
    for product, record in result.items():
        report = reports[product]
        if (record is None) != (report is None):
            raise ValueError("Eligibility changed")
        if record is None:
            continue
        if not (
            0 < report["edge"] < 32
            and len(report["bias"]) == 17
            and all(map(math.isfinite, report["bias"]))
        ):
            raise ValueError("Invalid learned frame")
        for seed in ("42", "7"):
            rows = record[seed]["conditional"]
            if rows.keys() != report[seed].keys():
                raise ValueError("Attachment decisions changed")
            for key, alternatives in report[seed].items():
                if (
                    set(alternatives) != set(METHODS)
                    or alternatives["control"] != rows[key][-1]
                ):
                    raise ValueError("Control mismatch")
                rows[key][-1] = alternatives[method]
    return result


def frame_rows(truth, seed, reports):
    partners = json.loads(Path("normal_parts_texture_partner_results.json").read_text())
    reference = replace(partners, "single")
    surface = json.loads(Path("normal_parts_texture_supports_results.json").read_text())
    variants = [dict(texture_rows(truth, seed, surface))]
    for method in METHODS:
        with using_partners(substitute(reference, reports, method)):
            variants.append(dict(texture_rows(truth, seed, surface)))
    for p, base in variants[0].items():
        yield (
            p,
            {
                k: (t, [variant[p][k][1][-1] for variant in variants])
                for k, (t, _) in base.items()
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    reports = json.loads(Path("normal_parts_path_frame_results.json").read_text())
    for seed in (42, 7):
        result = summarize_rows(frame_rows(truth, seed, reports), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
