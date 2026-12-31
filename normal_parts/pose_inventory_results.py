"""Audit surplus component masks and the controls for overlapping poses."""

import argparse
import json
import math
from pathlib import Path

from .endpoint_direction_results import direction_rows
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations

CONTROLS = ("centers", "axes", "texture", "confirmed")
METHODS = (*CONTROLS, "expanded")


def compare(base, record, seed):
    rows = {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if record is None:
        return rows
    run = record[str(seed)]
    if (
        len(run["limits"]) != 2
        or not all(0 <= v < math.inf for v in [*run["limits"], run["texture"]])
        or not run["images"].keys() <= base.keys()
    ):
        raise ValueError("Invalid pose calibration")
    for key, options in run["images"].items():
        if (
            len(options) != len(CONTROLS)
            or not any(options)
            or (options[2] is not None and options[2] != options[1])
        ):
            raise ValueError("Invalid pose controls")
        t, masks = rows[key]
        for j, option in enumerate(options, 1):
            if option is None:
                continue
            total, hits, area = option
            if (
                total != t
                or any(type(v) is not int for v in option)
                or not 0 < area <= 640**2
                or not 0 <= hits <= min(t, area)
            ):
                raise ValueError("Invalid pose counts")
            masks[j] = [hits, area]
        # Expand a prior prediction roughly the size of one object to two.
        # Keep tiny, absent and enclosure-wide responses unchanged.
        if options[-1] is not None:
            area = options[-1][-1]
            if area <= 4 * masks[0][1] and masks[0][1] < area:
                masks[-1] = masks[-2]
    return rows


def pose_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_endpoint_direction_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in direction_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(pose_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_pose_inventory_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
