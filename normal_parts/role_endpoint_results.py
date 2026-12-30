"""Verify fixed context controls and compact translated pixel counts."""

import json
import sys
from copy import deepcopy
from pathlib import Path

from .role_context_results import delta
from .role_endpoint import METHODS
from .role_ownership import summary


def changes(current, previous, context):
    controls = deepcopy(current)
    result = {}
    for product, row in controls.items():
        if row is None:
            continue
        limits = row["limits"]
        for name in METHODS:
            if limits.pop(name) != limits["context_field"]:
                raise ValueError("Threshold changed")
        changed = {}
        for key, (truth, masks) in row["images"].items():
            baseline = masks["context_field"]
            options = [masks.pop(name) for name in METHODS]
            for hits, area, score in options:
                if (
                    score != baseline[2]
                    or not 0 <= hits <= min(area, truth)
                    or area > baseline[1]
                ):
                    raise ValueError("Invalid translation counts or score")
            if any(option != baseline for option in options):
                if max(row["explained"]) <= 0.5:
                    raise ValueError("Inactive model moved a mask")
                changed[key] = [option[:2] for option in options]
        result[product] = changed
    if delta(controls, previous) != context:
        raise ValueError("Context controls changed")
    return result


def compare(current, seed):
    motion = json.loads(Path("normal_parts_role_motion_results.json").read_text())
    context = json.loads(Path("normal_parts_role_context_results.json").read_text())
    return changes(current, motion[seed], context[seed])


if __name__ == "__main__":
    seed = sys.argv[1]
    current = json.load(sys.stdin)
    archive = json.loads(Path("normal_parts_role_endpoint_results.json").read_text())
    if compare(current, seed) != archive[seed]:
        raise ValueError("Translation counts changed")
    print(json.dumps(summary(current), indent=2))
