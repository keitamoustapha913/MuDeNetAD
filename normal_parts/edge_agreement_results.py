"""Recount independently reconstructed exterior gaps against earlier predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import item_peel_results as prior
from .edge_agreement import accept, replacement_limit, threshold
from .edge_prior import recount
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def combine(items, record, spatial=None):
    spatial = {} if spatial is None else spatial
    used = set()
    proposals = {}
    if record is not None:
        calibration = np.asarray(record["validation"])
        if (
            calibration.ndim != 2
            or calibration.shape[1] != 3
            or not np.all((calibration >= 0) & (calibration <= 1))
        ):
            raise ValueError("Invalid simulated overlaps")
        limit = replacement_limit(calibration)
        proposals = record["proposals"]
        if (
            threshold(calibration) != record["limit"]
            or not proposals.keys() <= items.keys()
        ):
            raise ValueError("Changed calibration or unexpected photographs")
    result = {}
    for key, (n, options) in items.items():
        old = options[-1]
        new = old
        if key in proposals:
            learned, median, score = proposals[key]
            for t, h, a in (learned, median):
                if not (
                    all(type(v) is int for v in (t, h, a))
                    and n == t
                    and 0 <= h <= min(n, a)
                    and a <= 640**2
                ):
                    raise ValueError("Invalid exterior counts")
            if not learned[2] or not 0 <= score <= 2 * min(learned[2], median[2]) / (
                learned[2] + median[2]
            ):
                raise ValueError("Impossible agreement")
            if accept(old[1] > 0, score, limit):
                if old[1]:
                    if key not in spatial:
                        raise ValueError("Missing prior mask for edge replacement")
                    new = recount(spatial[key], [n, *old], median, learned, score)
                    used.add(key)
                else:
                    new = learned[1:]
        result[key] = n, [old, new]
    if used != spatial.keys():
        raise ValueError("Unexpected spatial record")
    return result


def product_rows(truth, records, seed):
    if records.keys() != truth.keys() or any(
        set(row) != set(map(str, SEEDS)) for row in records.values()
    ):
        raise ValueError("Unexpected products or seeds")
    inputs = prior.product_rows(
        truth, json.loads(Path("normal_parts_item_peel_results.json").read_text()), seed
    )
    spatial = json.loads(Path("normal_parts_edge_prior_results.json").read_text())
    if not spatial.keys() <= truth.keys():
        raise ValueError("Unknown spatial collection")
    return {
        p: combine(
            items,
            records[p][str(seed)],
            spatial[p][str(seed)] if p in spatial else None,
        )
        for p, items in inputs.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_edge_agreement_results.json").read_text())
    for seed in SEEDS:
        data = product_rows(truth, records, seed)
        changes = [
            (p, k, n, b)
            for p, items in data.items()
            for k, (n, (a, b)) in items.items()
            if a != b
        ]
        print(json.dumps([seed, changes, summarize_rows(data.items(), ("edge",))]))
