"""Compare mixture decisions on early and current incoming masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import remaining_regions_results as previous
from .material_regions_results import region_rows, summarize_rows
from .mixture_depletion import roles
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS

METHODS = ("half", "minimum", "learned")


def compare(base, old, record):
    if (old is None) != (record is None):
        raise ValueError("Region eligibility changed")
    if record is None:
        return {key: (n, [opts[-1]] * 4) for key, (n, opts) in base.items()}
    limits = record["limits"]
    if (
        record["areas"] != old["areas"]
        or len(limits) != len(old["areas"]) - 1
        or not np.isfinite(limits).all()
        or not record["test"].keys() <= base.keys()
    ):
        raise ValueError("Invalid regions or limits")
    result = {}
    for key, (total, opts) in base.items():
        incoming = opts[-1]
        row = [incoming] * 4
        prior = old["images"].get(key)
        expected = prior[1][0] if prior else []
        if key in record["test"]:
            values, counts = record["test"][key]
            if any(
                not np.isfinite(score) or (ratio is not None and not 0 <= ratio <= 51)
                for score, ratio in values
            ):
                raise ValueError("Invalid mixture scores")
            ids = roles(values, limits)
            if not any(ids) or ids[0] != expected:
                raise ValueError("Changed original decisions")
            for i, (selected, areas) in enumerate(zip(ids, counts, strict=True), 1):
                if bool(selected) != (areas is not None):
                    raise ValueError("Changed alarm")
                if areas is None:
                    continue
                n, h, a = areas
                if n != total or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid pixel counts")
                if i == 1 and areas[1:] != prior[2][0]:
                    raise ValueError("Changed original mask")
                if not incoming[1]:
                    row[i] = areas[1:]
        elif expected:
            raise ValueError("Missing original alarm")
        result[key] = (total, row)
    return result


def report(truth, records, seed):
    def archive(name):
        return json.loads(Path(f"normal_parts_{name}_results.json").read_text())

    old = archive("region_mixture")[str(seed)]
    final = archive("remaining_regions")
    if not truth.keys() == records.keys() == old.keys() == final.keys():
        raise ValueError("Changed product sets")

    def summarize(rows):
        return summarize_rows(
            ((p, compare(items, old[p], records[p])) for p, items in rows), METHODS
        )

    early = region_rows(truth, seed, archive("material_regions")[str(seed)])
    transferred = previous.previous.product_rows(
        truth, archive("rough_refinement"), seed
    )
    current = ((p, previous.compare(items, final[p])) for p, items in transferred)
    return summarize(early), summarize(current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(
        Path("normal_parts_mixture_depletion_results.json").read_text()
    )
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, records[str(seed)], seed)]))
