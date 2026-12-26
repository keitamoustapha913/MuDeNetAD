"""Replay a validation-only choice between already verified integrated fits."""

import json
from pathlib import Path

import numpy as np

from .local_trace_results import compare
from .median_inspector import audit
from .palette_uncertainty import decide
from .patch_balance_results import read


def evaluate(root):
    scores = read(root / "normal_parts_palette_uncertainty.json.xz")
    earlier = read(root / "normal_parts_local_trace.json.xz")
    selected = read(root / "normal_parts_palette_live.json.xz")
    validated = read(root / "normal_parts_role_hard.json.xz")
    order = ("42", "7", "13", "17", "23", "31")
    if any(set(data) != set(order) for data in (scores, earlier, selected, validated)):
        raise ValueError("Incomplete set of validation or test reports")
    records = {}
    choices = {}
    for seed in order:
        values = np.asarray(scores[seed])
        decision = decide(values)
        if values.mean(1).tolist() != validated[seed]["limits"]["loss"]:
            raise ValueError("Validation losses do not reproduce the archived fit")
        compare(earlier[seed]["images"], selected[seed]["images"])
        records[seed] = (selected if decision["selected"] else earlier)[seed]
        choices[seed] = decision
    return {"selection": choices, **audit(records)}


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
