"""Audit reruns and save only contextual mask changes relative to motion controls."""

import json
import math
import sys
from pathlib import Path

from .role_ownership import summary

NEW = ("mean_field", "context_field")


def delta(current, previous):
    if current.keys() != previous.keys():
        raise ValueError("Product set changed")
    result = {}
    for product, row in current.items():
        old = previous[product]
        if row is None or old is None:
            if row is not old:
                raise ValueError("Eligibility changed")
            continue
        limits = old["limits"]
        if row["limits"] != {**limits, **dict.fromkeys(NEW, limits["nearest_travel"])}:
            raise ValueError("Threshold changed")
        if row["images"].keys() != old["images"].keys():
            raise ValueError("Candidates changed")
        gains = row["explained"]
        if not gains or any(not math.isfinite(x) or x > 1 for x in gains):
            raise ValueError("Invalid validation gains")
        changes = {}
        for name, (truth, masks) in row["images"].items():
            actual, refs = old["images"][name]
            if (
                truth != actual
                or masks.keys() != refs.keys() | set(NEW)
                or any(masks[k] != v for k, v in refs.items())
            ):
                raise ValueError("Control changed")
            fallback = refs["nearest_travel"]
            for method in NEW:
                hits, area, score = masks[method]
                if not 0 <= hits <= min(area, truth) or score != fallback[2]:
                    raise ValueError("Invalid pixel counts or alarm score")
            if any(masks[k] != fallback for k in NEW):
                if max(gains) <= 0.5:
                    raise ValueError("Inactive context changed prediction")
                changes[name] = [masks[k][:2] for k in NEW]
        result[product] = {"explained": gains, "changes": changes}
    return result


if __name__ == "__main__":
    previous = json.loads(Path("normal_parts_role_motion_results.json").read_text())
    saved = json.loads(Path("normal_parts_role_context_results.json").read_text())
    seed = sys.argv[1]
    current = json.load(sys.stdin)
    if delta(current, previous[seed]) != saved[seed]:
        raise ValueError("Context predictions differ from archive")
    print(json.dumps(summary(current), indent=2))
