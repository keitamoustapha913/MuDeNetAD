"""Replay visible-component corrections on the previously learned region route."""

import json
from pathlib import Path

from . import landmark_offset_results as prior
from .contextual_vacancy import replace_vacancy
from .logical_scan_results import summarize
from .shared_completion_results import METHODS
from .shared_completion_results import run as check
from .verified_pair_results import validate


def compare(rows, study):
    changes = {k: {} for k in METHODS}
    limits = study["limits"]
    for key, (t, masks) in study["images"].items():
        validate(rows[key], t)
        for k, (h, p, v) in masks.items():
            if replace_vacancy(
                rows[key][2], masks["center"][2], v, (limits["center"], limits[k])
            ):
                changes[k][key] = [t, h, p]
    return {
        k: {"changes": diff, "metrics": summarize(rows | diff)}
        for k, diff in changes.items()
    }


def run(root, *, return_rows=False):
    check(root)
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_spot_context_results.json").read_text()
    )
    archive = json.loads(
        (root / "normal_parts_shared_completion_results.json").read_text()
    )
    trials = {}
    for name, pairs in reference.items():
        trials[name] = {}
        for seed in archive:
            if seed not in pairs:
                raise ValueError("Missing region fit")
            images = rows[name][seed]
            checks = compare(images, archive[seed][name]["vacancy"])
            trials[name][seed] = checks
            images.update(checks["shared"]["changes"])
    if return_rows:
        return rows
    return {
        "products": {
            name: {s: summarize(images) for s, images in pairs.items()}
            for name, pairs in rows.items()
        },
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(".")), allow_nan=False, separators=(",", ":")))
