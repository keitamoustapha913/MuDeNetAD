"""Recount joint material deficits and controls on top of the pixel-context detector."""

import argparse
import json
from pathlib import Path

from . import pixel_context_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate

RULES = ("separate", "coarse", "median", "wide", "joint")


def previous(root):
    data = prior.previous(root)
    archive = json.loads((root / "normal_parts_pixel_context_results.json").read_text())
    for name, pairs in data.items():
        for seed, rows in pairs.items():
            rows.update(prior.audit(rows, archive[name][seed])["joint"]["changes"])
    return data


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete test set")
    if not 0 <= study["reliability"] <= 1:
        raise ValueError("Invalid patch reliability")
    fit = study["fit"]
    if fit is not None and (
        study["reliability"] <= 0.9
        or len(set(fit["ids"])) != 2
        or not 0 <= fit["remaining"] < 0.5
        or len(fit["limits"]) != 2
        or min(fit["limits"]) < 0
    ):
        raise ValueError("Invalid coverage fit")
    changes = {k: {} for k in RULES}
    for key, (t, masks) in study["images"].items():
        if t != rows[key][0] or masks.keys() - set(RULES) or (masks and fit is None):
            raise ValueError("Invalid proposal source")
        for rule, counts in masks.items():
            validate(counts, t)
            if not counts[2]:
                raise ValueError("Empty coverage proposal")
            changes[rule][key] = counts
        for small, large in [
            ("coarse", "separate"),
            ("median", "joint"),
            ("joint", "wide"),
        ]:
            if small in masks:
                _, h, p = masks[small]
                _, H, P = masks.get(large, (0, 0, 0))
                if h > H or p - h > P - H:
                    raise ValueError("Inconsistent nested masks")
    return {
        rule: {"changes": diff, "metrics": summarize(rows | diff)}
        for rule, diff in changes.items()
    }


def run(root, directory=None):
    data = previous(root)
    report = {}
    archive = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_shared_coverage_results.json").read_text()
        )
    )
    for name, pairs in data.items():
        report[name] = {}
        if directory:
            archive[name] = {}
        for seed, rows in pairs.items():
            if directory:
                archive[name][seed] = json.loads(
                    (directory / f"{name}_{seed}.json").read_text()
                )
            report[name][seed] = {
                "prior": summarize(rows),
                **audit(rows, archive[name][seed]),
            }
    return archive if directory else report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
