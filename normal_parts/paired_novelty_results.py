"""Measure the cost of replacing broad relationship alarms with local masks."""

import json
import math
import sys
from pathlib import Path

from .inventory_texture_results import report
from .verified_pair_results import validate

MODES = ("any_0.5", "any_1.0", "conflict_0.5", "conflict_1.0")


def compare(prior, record):
    rows = {
        prefix + k: prior.copy()
        for prefix in ("fallback_", "narrow_", "")
        for k in MODES
    }
    rows["before"] = prior
    if record is None:
        return rows
    if not record["limits"] or not all(
        math.isfinite(x) and x > 0 for x in record["limits"].values()
    ):
        raise ValueError("Invalid normal limits")
    if prior.keys() != record["images"].keys():
        raise ValueError("Incomplete context evaluation")
    for k, (truth, proposals) in record["images"].items():
        validate(prior[k], truth)
        for name, pair in proposals.items():
            validate([truth, *pair], truth)
            if name not in MODES or pair[1] == 0:
                raise ValueError("Invalid local mask")
            rows[name][k] = [truth, *pair]
            if not prior[k][2]:
                rows["fallback_" + name][k] = [truth, *pair]
            if 0 < pair[1] < prior[k][2]:
                rows["narrow_" + name][k] = [truth, *pair]
        for inner, outer in (
            ("conflict_1.0", "conflict_0.5"),
            ("any_1.0", "any_0.5"),
            ("conflict_1.0", "any_1.0"),
            ("conflict_0.5", "any_0.5"),
        ):
            h, p = proposals.get(inner, [0, 0])
            a, b = proposals.get(outer, [0, 0])
            if not 0 <= a - h <= b - p:
                raise ValueError("Changed component support")
    return rows


def run(root, archive):
    return report(root, archive, "context", compare, include_texture=True)


if __name__ == "__main__":
    archive = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "normal_parts_paired_novelty_results.json.xz"
    )
    print(json.dumps(run(Path("."), archive), allow_nan=False, separators=(",", ":")))
