"""Audit expanded vacancy counts against the previous pixel-ownership experiment."""

import json
from pathlib import Path

from .role_motion import POLICIES
from .role_ownership import METHODS, summary


def audit(row, previous):
    if row is None or previous is None:
        if row is not previous:
            raise ValueError("Eligibility changed")
        return
    if row["limits"] != dict.fromkeys(POLICIES, previous["limits"]["calibrated"]):
        raise ValueError("Presence calibration changed")
    if row["images"].keys() != previous["images"].keys():
        raise ValueError("Candidate set changed")
    for key, (truth, masks) in row["images"].items():
        before, baseline = previous["images"][key]
        if (
            truth != before
            or set(masks) != set(POLICIES)
            or any(masks[k] != baseline[k] for k in METHODS)
        ):
            raise ValueError("Reference counts changed")
        for method, control in zip(
            POLICIES[3:], ("nearest", "transferred", "transferred"), strict=True
        ):
            hits, area, score = masks[method]
            h, p, v = baseline[control]
            if score != v or not h <= hits <= truth or area - hits < p - h:
                raise ValueError("Evidence inconsistent with expansion")


def verify(root):
    data = json.loads((root / "normal_parts_role_motion_results.json").read_text())
    reference = json.loads(
        (root / "normal_parts_role_ownership_results.json").read_text()
    )
    if data.keys() != reference.keys():
        raise ValueError("Invalid seeds")
    for seed, rows in data.items():
        if rows.keys() != reference[seed].keys():
            raise ValueError("Invalid products")
        for key, row in rows.items():
            audit(row, reference[seed][key])
    return {seed: summary(rows) for seed, rows in data.items()}


if __name__ == "__main__":
    print(json.dumps(verify(Path(".")), allow_nan=False, indent=2))
