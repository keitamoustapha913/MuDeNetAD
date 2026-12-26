"""Compare neighborhood reconstruction with spatial means on material routes."""

import argparse
import json
import math
from pathlib import Path

from .inventory_texture_results import report
from .verified_pair_results import validate

SOURCES = tuple(f"{mode}_{i}" for mode in ("normal", "predicted") for i in (3, 7))
MODES = tuple(k + suffix for k in SOURCES for suffix in ("_0.25", "_0.5"))


def compare(prior, record):
    rows = {
        name: prior.copy()
        for key in MODES
        for name in (key, "fallback_" + key, "larger_" + key, "smaller_" + key)
    }
    rows["before"] = prior
    if record is None:
        return rows
    limits = record["limits"]
    if set(limits) != set(SOURCES) or not all(
        math.isfinite(x) and x > 0 for x in limits.values()
    ):
        raise ValueError("Invalid normal feature limits")
    if record["images"].keys() != prior.keys():
        raise ValueError("Incomplete evaluation")
    for k, (truth, proposals) in record["images"].items():
        validate(prior[k], truth)
        for key, pair in proposals.items():
            validate([truth, *pair], truth)
            if key not in MODES or pair[1] == 0:
                raise ValueError("Invalid material prediction")
            rows[key][k] = [truth, *pair]
            if not prior[k][2]:
                rows["fallback_" + key][k] = [truth, *pair]
            if pair[1] > prior[k][2]:
                rows["larger_" + key][k] = [truth, *pair]
            if pair[1] < prior[k][2] or not prior[k][2]:
                rows["smaller_" + key][k] = [truth, *pair]
        for name in SOURCES:
            h, p = proposals.get(name + "_0.5", [0, 0])
            a, b = proposals.get(name + "_0.25", [0, 0])
            if not 0 <= a - h <= b - p:
                raise ValueError("Non-nested material masks")
    return rows


def run(root, archive, *, transfer=False, integrated=False, live=None):
    if transfer and integrated or live and not integrated:
        raise ValueError("Live verification requires the integrated material policy")
    if integrated:
        return report(
            root,
            archive,
            "material",
            compare,
            live,
            include_texture=True,
            selected="fallback_predicted_3_0.25",
        )
    if transfer:
        return report(root, archive, None, compare, include_texture=True)
    return report(root, archive, "material", compare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_material_neighbors_results.json.xz"),
    )
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--integrated", action="store_true")
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                Path("."),
                args.archive,
                transfer=args.transfer,
                integrated=args.integrated,
                live=args.live,
            ),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
