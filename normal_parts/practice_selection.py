"""Select an insert segmenter using generated defects on normal validation images."""

import json
from pathlib import Path

from .calibrated_insert import CalibratedInsert
from .patch_balance_results import read
from .slender_insert import Slender
from .trace_inspector import SupportedTraceInspector


def quality(limits):
    # The existing strong mask uses logits > 2. Compare models there, before
    # growing regions. False positives anywhere in the photo count against Dice.
    return limits["practice"][12]


def select(train, val, seed):
    best = None
    for start in range(seed, seed + 3):
        model = CalibratedInsert.learn(train, val, start)
        if best is None or quality(model.limits) > quality(best.limits):
            best = model
    return Slender(best.net, best.limits)


class PracticeInspector(SupportedTraceInspector):
    fit_slender = staticmethod(select)


def audit(root):
    records = read(root / "normal_parts_calibrated_insert.json.xz")
    extra = read(root / "normal_parts_extra_starts.json.xz")
    result = {}
    for seed, original in records.items():
        scores = {}
        for start in range(int(seed), int(seed) + 3):
            run = original if start == int(seed) else extra[str(start)]
            if run["images"].keys() != original["images"].keys():
                raise ValueError("Missing validation of test coverage")
            scores[start] = quality(run["limits"])
        result[seed] = {"scores": scores, "selected": max(scores, key=scores.get)}
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), allow_nan=False))
