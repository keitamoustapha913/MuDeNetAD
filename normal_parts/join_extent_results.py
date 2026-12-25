"""Verify fresh linked-route masks against the five-product reference."""

import argparse
import json
from pathlib import Path

from . import spot_context_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete join study")
    changes = {
        k: {}
        for k in (
            "observed",
            "learned",
            "narrow",
            "wide",
            "refit_11",
            "refit_19",
            "refit_37",
        )
    }
    for key, (before, masks) in study["images"].items():
        validate(before, rows[key][0])
        if before != rows[key]:
            raise ValueError(
                f"Different previous prediction on {key}: {before} vs {rows[key]}"
            )
        for method, counts in masks.items():
            validate(counts, before[0])
            if method not in changes or not before[2] or counts[2] <= before[2]:
                raise ValueError("Invalid replacement")
            overlap = min(before[1], counts[1]) + min(
                before[2] - before[1], counts[2] - counts[1]
            )
            if 2 * overlap <= before[2]:
                raise ValueError("Impossible mask agreement")
            changes[method][key] = counts
    return {
        "prior": summarize(rows),
        "probe": study["probe"],
        **{
            k: {"changes": v, "metrics": summarize(rows | v)}
            for k, v in changes.items()
        },
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_join_extent_results.json").read_text())
    )
    report = {}
    comparisons = {}
    for product, pairs in rows.items():
        report[product] = {}
        for seed, images in pairs.items():
            if routes[product][seed]["route"] == "linked":
                if directory:
                    archive.setdefault(product, {})[seed] = json.loads(
                        (directory / f"{seed}.json").read_text()
                    )
                controls = audit(images, archive[product][seed])
                comparisons.setdefault(product, {})[seed] = controls
                images.update(controls["learned"]["changes"])
            report[product][seed] = summarize(images)
    if return_rows:
        return rows
    return archive if directory else {"products": report, "linked": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
