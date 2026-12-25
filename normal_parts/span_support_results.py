"""Replay linked-route width conflicts with and without learned support."""

import argparse
import json
from pathlib import Path

from . import inventory_vote_results as prior
from .logical_scan_results import summarize
from .span_support import KINDS
from .verified_pair_results import validate


def changes(images, study):
    if images.keys() != study["images"].keys():
        raise ValueError("Different image set")
    relaxed = {}
    accepted = {}
    for key, (t, proposal) in study["images"].items():
        validate(images[key], t)
        if proposal is None:
            continue
        kind, expected, counts = proposal
        validate(counts, t)
        if kind not in KINDS or expected not in ("gap", "single") or not counts[2]:
            raise ValueError("Invalid span proposal")
        relaxed[key] = counts
        if kind == expected:
            accepted[key] = counts
    return relaxed, accepted


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_span_support_results.json").read_text())
    )
    report = {}
    comparisons = {}
    for product, pairs in rows.items():
        report[product] = {}
        for seed, images in pairs.items():
            if routes[product][seed]["route"] == "linked":
                if directory:
                    archive[seed] = json.loads((directory / f"{seed}.json").read_text())
                study = archive[seed]
                relaxed, accepted = changes(images, study)
                if study["quartile"].keys() != relaxed.keys():
                    raise ValueError("Incomplete width control")
                simple = {
                    k: v
                    for k, v in relaxed.items()
                    if study["quartile"][k] == study["images"][k][1][1]
                }
                comparisons[seed] = {
                    "quartile": summarize(images | simple),
                    "quartile_matches": simple == accepted,
                    "prior": summarize(images),
                    "relaxed": summarize(images | relaxed),
                    "proposals": list(relaxed),
                    "accepted": accepted,
                    "probe": study["probe"],
                }
                images.update(accepted)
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
