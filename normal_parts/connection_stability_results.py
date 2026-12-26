"""Cross each independent relationship fit with both upstream predictions."""

import json
from pathlib import Path

import numpy as np

from .connection_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read


def ensemble(members):
    keys = members[0]["scores"].keys()
    if any(m["scores"].keys() != keys for m in members):
        raise ValueError("Unpaired ensemble observations")
    return {
        "limit": float(np.mean([m["limit"] for m in members])),
        "scores": {k: float(np.mean([m["scores"][k] for m in members])) for k in keys},
    }


def substitute(reference, model):
    limits = reference["limits"]
    # Translate each logit to the reference scale, preserving its signed
    # distance to the chosen 90th percentile. Only replay the selected rule.
    shift = limits["quantiles"][2][0] - model["limit"]
    scores = model["scores"]
    if {k for k, v in reference["images"].items() if v is not None} != scores.keys():
        raise ValueError("Incompatible path observations")
    return {
        "limits": limits,
        "images": {
            k: None if v is None else [scores[k] + shift, *v[1:]]
            for k, v in reference["images"].items()
        },
    }


def audit(root):
    records = read(root / "normal_parts_connection_witness_results.json.xz")
    outline = read(root / "normal_parts_connection_extent_results.json.xz")
    old = read(root / "normal_parts_junction_live.json.xz")
    trials = read(root / "normal_parts_connection_stability.json.xz")
    extra = list(map(str, range(20, 40)))
    if set(trials) != set(records) | set(extra):
        raise ValueError("Incomplete seed comparison")
    for s, record in records.items():
        ref = {k: v[0] for k, v in record["images"].items() if v is not None}
        if trials[s] != {"limit": record["limits"]["quantiles"][2][0], "scores": ref}:
            raise ValueError("Fit did not reproduce")
    report = {}
    for seed, products in old.items():
        prior = products["splicing_connectors"]["images"]
        result = {}
        models = {s: trials[s] for s in extra}
        for n in range(0, len(extra), 5):
            models[f"group_{n // 5}"] = ensemble([trials[s] for s in extra[n : n + 5]])
        for s, model in models.items():
            stage = substitute(records[seed], model)
            rows = compare(prior, stage, outline)["selected"]
            result[s] = summarize(rows)
        report[seed] = result
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), allow_nan=False))
