"""Choose a complete mask of median area from independent normal-only fits."""

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def middle(areas):
    # Break ties with the first matching fit in the predetermined order.
    if len(areas) < 3 or len(areas) % 2 == 0:
        raise ValueError("Expected an odd number of at least three predictions")
    return areas.index(sorted(areas)[len(areas) // 2])


@dataclass
class MedianInspector:
    models: tuple

    @classmethod
    def learn(cls, train, val, seeds):
        from .trace_inspector import SupportedTraceInspector

        if len(set(seeds)) != len(seeds):
            raise ValueError("Repeated training seed")
        middle([0] * len(seeds))
        return cls(
            tuple(SupportedTraceInspector.learn(train, val, seed) for seed in seeds)
        )

    def predict(self, image):
        masks = [model.predict(image) for model in self.models]
        return masks[middle([int(mask.sum()) for mask in masks])]


def replay(records):
    first = records[0]
    if any(rows.keys() != first.keys() for rows in records):
        raise ValueError("Mismatched test photos")
    result = {}
    for key, (truth, _, _) in first.items():
        candidates = [rows[key] for rows in records]
        for row in candidates:
            validate(row, truth)
        result[key] = candidates[middle([row[2] for row in candidates])]
    return result


def audit(records):
    if any(d["route"] != "repeated" for d in records.values()):
        raise ValueError("Unexpected route")
    rows = {seed: d["images"] for seed, d in records.items()}
    return {
        "individual": {s: summarize(r) for s, r in rows.items()},
        "groups": {
            ",".join(group): summarize(replay([rows[s] for s in group]))
            for group in combinations(rows, 3)
        },
    }


if __name__ == "__main__":
    root = Path(".")
    base = read(root / "normal_parts_supported_live.json.xz")
    extra_path = root / "normal_parts_supported_extra.json.xz"
    extra = read(extra_path) if extra_path.exists() else {}
    order = ("42", "7", "13", "17", "23", "31")
    if not extra_path.exists():
        order = order[:3]
    if set(base) != set(order[:3]) or set(extra) != set(order[3:]):
        raise ValueError("Incomplete fit set")
    reports = base | extra
    print(json.dumps(audit({s: reports[s] for s in order}), allow_nan=False))
