"""Recount regional edge proposals only where the previous mask was empty."""

import argparse
import json
from pathlib import Path

from . import span_support_results as prior
from .edge_presence import JOINTS, MODES
from .logical_scan_results import summarize
from .verified_pair_results import validate


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete edge study")
    changes = {k: {} for k in MODES + JOINTS}
    for key, (t, masks) in study["images"].items():
        validate(rows[key], t)
        for method, counts in masks.items():
            validate(counts, t)
            if method not in changes or not counts[2]:
                raise ValueError("Invalid edge proposal")
            if method in JOINTS:
                for source in ("color", MODES[JOINTS.index(method) + 1]):
                    _, h, p = masks.get(source, [0, 0, 0])
                    if counts[1] > h or counts[2] - counts[1] > p - h:
                        raise ValueError("Joint result exceeds source mask")
            if not rows[key][2]:
                changes[method][key] = counts
    return {
        k: {"changes": diff, "metrics": summarize(rows | diff)}
        for k, diff in changes.items()
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_edge_presence_results.json").read_text())
    )
    report = {}
    comparisons = {}
    for product, pairs in rows.items():
        report[product] = {}
        for seed, images in pairs.items():
            if routes[product][seed]["route"] == "regions":
                if directory:
                    archive.setdefault(product, {})[seed] = json.loads(
                        (directory / f"{seed}.json").read_text()
                    )
                controls = audit(images, archive[product][seed])
                comparisons.setdefault(product, {})[seed] = {
                    "prior": summarize(images),
                    **controls,
                }
                images.update(controls["count_joint"]["changes"])
            report[product][seed] = summarize(images)
    if return_rows:
        return rows
    return archive if directory else {"products": report, "regions": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
