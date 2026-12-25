"""Compare confidence rules on identical masks, including new contact initializations."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import crease_context_results as prior
from .contact_confidence import Confidence
from .contact_confidence_check import FRESH
from .inner_contact import confident, reliable
from .logical_scan_results import summarize
from .verified_pair_results import validate


def audit(rows, study, original):
    previous = original["validation"]
    if (
        set(study["models"]) != set(previous) | set(map(str, FRESH))
        or rows.keys() != study["images"].keys()
    ):
        raise ValueError("Incomplete confidence study")
    trials = {}
    for trial, (validation, both, peak) in study["models"].items():
        if trial in previous and validation != previous[trial]:
            raise ValueError("Different validation results")
        rules = {"learned": Confidence(*both), "peak": Confidence(*peak)}
        changes = {name: {} for name in ("margin", "peak", "learned")}
        for key, (t, candidates) in study["images"].items():
            validate(rows[key], t)
            if trial in previous:
                expected = original["images"][key][1].get(trial)
                observed = candidates.get(trial)
                if observed is not None:
                    observed = [observed[0], observed[2]]
                if observed != expected:
                    raise ValueError("Different contact proposals")
            if trial not in candidates:
                continue
            scores, fifth, pixels = candidates[trial]
            values = np.column_stack([scores, fifth])
            if (
                values.shape != (2, 2)
                or not np.isfinite(values).all()
                or (values[:, 0] < values[:, 1]).any()
                or not min(scores) < 0 <= max(scores)
            ):
                raise ValueError("Invalid peak measurements")
            counts = [t, *pixels]
            validate(counts, t)
            if rows[key][2] or not counts[2] or not reliable(validation):
                continue
            if confident(scores):
                changes["margin"][key] = counts
            for name, rule in rules.items():
                if rule.missing(values):
                    changes[name][key] = counts
        trials[trial] = {
            "enabled": reliable(validation),
            **{
                name: {"changes": diff, "metrics": summarize(rows | diff)}
                for name, diff in changes.items()
            },
        }
    return trials


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_inner_contact_stability_results.json").read_text()
    )
    archive = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_contact_confidence_results.json").read_text()
        )
    )
    trials = {}
    for name, pairs in reference.items():
        trials[name] = {}
        for seed, original in pairs.items():
            if directory:
                archive.setdefault(name, {})[seed] = json.loads(
                    (directory / f"{name}_{seed}.json").read_text()
                )
            images = rows[name][seed]
            checks = audit(images, archive[name][seed], original)
            trials[name][seed] = checks
            images.update(checks[seed]["learned"]["changes"])
    if return_rows:
        return rows
    products = {
        name: {seed: summarize(images) for seed, images in pairs.items()}
        for name, pairs in rows.items()
    }
    return archive if directory else {"products": products, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
