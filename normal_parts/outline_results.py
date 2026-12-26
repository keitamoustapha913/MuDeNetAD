"""Compare aligned extensions and synthetic texture learning on verified predictions."""

import json
from pathlib import Path

from .component_completion_results import corrected
from .logical_scan_results import summarize
from .patch_balance_results import read
from .profile_progress import verified_rows
from .repair_audit import change


def evaluate(root):
    products, _ = verified_rows(root)
    network, shape, joint = [
        read(root / f"normal_parts_{name}_results.json.xz")
        for name in ("textured_insert", "extension_fit", "insert_outline")
    ]
    if not products.keys() == network.keys() == shape.keys() == joint.keys():
        raise ValueError("Unpaired fits")
    reports = {}
    for seed, rows in products.items():
        prior = rows["pushpins"]
        experiments = {}
        for name, source, key in (
            ("texture", network, "11_0"),
            ("overlap", shape, "0.0_0.6_0.05"),
            ("extension", shape, "0.15_0.6_0.05"),
            ("raw", joint, "raw"),
            ("color", joint, "color"),
            ("prefer", joint, "prefer"),
            ("joint", joint, "joint"),
        ):
            experiments[name] = corrected(prior, [(source[seed], key)])
        if (
            experiments["texture"] != experiments["raw"]
            or experiments["extension"] != experiments["color"]
        ):
            raise ValueError("Separate and combined fits disagree")
        reports[seed] = {
            name: summarize(images) for name, images in experiments.items()
        }
        reports[seed]["changes"] = {
            name: change(prior, experiments[name]) for name in ("prefer", "joint")
        }
    return reports


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))
