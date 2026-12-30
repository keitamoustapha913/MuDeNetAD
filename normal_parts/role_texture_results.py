"""Audit texture masks against unchanged endpoint and context controls."""

import json
import sys
from copy import deepcopy
from pathlib import Path

from .role_endpoint_results import compare as check_endpoint
from .role_ownership import summary
from .role_texture import METHODS


def separate(current):
    controls = deepcopy(current)
    result = {}
    for product, row in controls.items():
        if row is None:
            continue
        limits = row["limits"]
        for name in METHODS:
            if limits.pop(name) != limits["inset_endpoint"]:
                raise ValueError("Threshold changed")
        changed = {}
        for key, (truth, masks) in row["images"].items():
            baseline = masks["inset_endpoint"]
            options = [masks.pop(name) for name in METHODS]
            for hits, area, score in options:
                if score != baseline[2] or not 0 <= hits <= min(area, truth):
                    raise ValueError("Invalid outline counts or score")
            if any(option != baseline for option in options):
                if max(row["explained"]) <= 0.5:
                    raise ValueError("Inactive model changed an outline")
                changed[key] = [option[:2] for option in options]
        result[product] = changed
    return controls, result


def compare(current, seed):
    controls, result = separate(current)
    endpoint = json.loads(Path("normal_parts_role_endpoint_results.json").read_text())
    if check_endpoint(controls, seed) != endpoint[seed]:
        raise ValueError("Endpoint controls changed")
    return result


if __name__ == "__main__":
    seed = sys.argv[1]
    current = json.load(sys.stdin)
    archive = json.loads(Path("normal_parts_role_texture_results.json").read_text())
    if compare(current, seed) != archive[seed]:
        raise ValueError("Texture counts changed")
    print(json.dumps(summary(current), indent=2))
