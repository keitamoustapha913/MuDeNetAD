"""Audit confidence margins with shared prior masks and independent contact fits."""

import argparse
import json
import math
from pathlib import Path

from . import crease_context_results as prior
from .inner_contact import confident, reliable
from .inner_contact_stability import ADDITIONAL, DEVELOPMENT
from .logical_scan_results import summarize
from .verified_pair_results import validate


def audit(rows, study, original, seed):
    validation = study["validation"]
    if (
        set(validation) != {seed, *map(str, DEVELOPMENT + ADDITIONAL)}
        or rows.keys() != study["images"].keys()
    ):
        raise ValueError("Incomplete contact trials")
    if original["models"]["contact"]["validation"] != validation[seed]:
        raise ValueError("Different primary calibration")
    changes = {s: {"zero": {}, "margin": {}} for s in validation}
    for key, (t, candidates) in study["images"].items():
        validate(rows[key], t)
        expected = original["images"][key][1].get("expected_track")
        if (seed in candidates) != (expected is not None):
            raise ValueError("Different primary alarms")
        for trial, (scores, pixels) in candidates.items():
            if (
                trial not in validation
                or len(scores) != 2
                or not all(map(math.isfinite, scores))
                or not min(scores) < 0 <= max(scores)
            ):
                raise ValueError("Invalid candidate scores")
            counts = [t, *pixels]
            validate(counts, t)
            if trial == seed and counts != expected:
                raise ValueError("Different primary localization")
            if rows[key][2] or not counts[2] or not reliable(validation[trial]):
                continue
            changes[trial]["zero"][key] = counts
            if confident(scores):
                changes[trial]["margin"][key] = counts
    return {
        s: {
            "validation": validation[s],
            "enabled": reliable(validation[s]),
            **{
                k: {"changes": diff, "metrics": summarize(rows | diff)}
                for k, diff in v.items()
            },
        }
        for s, v in changes.items()
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_inner_contact_results.json").read_text()
    )
    archive = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_inner_contact_stability_results.json").read_text()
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
            checks = audit(images, archive[name][seed], original, seed)
            trials[name][seed] = checks
            images.update(checks[seed]["margin"]["changes"])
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
