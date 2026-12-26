"""Audit color model selection separately from downstream shape corrections."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read


def counts(record):
    return {
        k: [t, *z.get("neural_repeat", z.get("divider", [0, 0]))]
        for k, (t, z) in record["images"].items()
    }


def evaluate(root, *, hard=False):
    live = read(root / "normal_parts_local_trace.json.xz")
    original = read(root / "normal_parts_role_diagnostic.json.xz")
    name = "role_hard" if hard else "role_palette"
    proposed = read(root / f"normal_parts_{name}.json.xz")
    if (
        set(live) != {"42", "7", "13", "17", "23", "31"}
        or live.keys() != original.keys()
        or live.keys() != proposed.keys()
    ):
        raise ValueError("Incomplete paired starts")
    results = {}
    for seed, record in original.items():
        new = proposed[seed]
        before = counts(record)
        after = counts(new)
        changes = compare(before, after)
        differences = compare(live[seed]["images"], before)
        losses = new["limits"]["loss"]
        if len(losses) == 4:
            choice = ["original", "next", "third", "median"][losses.index(min(losses))]
        elif len(losses) == 5 and losses[-1] is None:
            choice = "fallback"
        else:
            raise ValueError("Unknown validation scores")
        if choice in ("original", "fallback") and changes["changed"]:
            raise ValueError("Original model did not reproduce")
        results[seed] = {
            "choice": choice,
            "old": summarize(before),
            "new": summarize(after),
            "changes": changes,
            "prior_logical_mismatches": [
                k for k in differences["changed"] if k.startswith("logical_anomalies/")
            ],
            "original": record["limits"],
            "selected": new["limits"],
        }
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            {
                mode: evaluate(Path("."), hard=mode == "hard")
                for mode in ("soft", "hard")
            },
            allow_nan=False,
        )
    )
