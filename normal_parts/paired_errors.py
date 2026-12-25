"""Separate missed pixels from extra pixels and count failures shared by refits."""

import json
from pathlib import Path

from .verified_pair_results import validate


def compare(pairs, group):
    a, b = pairs["42"], pairs["7"]
    if a.keys() != b.keys():
        raise ValueError("Different image sets")
    keys = [k for k in a if k.startswith(group + "/")]
    if not keys:
        raise ValueError("No defective images")
    for key in keys:
        truth = a[key][0]
        if truth <= 0:
            raise ValueError("Expected positive defect area")
        for rows in (a, b):
            validate(rows[key], truth)

    def loss(rows, column):
        return (
            100
            * sum(
                (rows[k][column] - rows[k][1]) / (rows[k][0] + rows[k][2]) for k in keys
            )
            / len(keys)
        )

    return {
        "images": len(keys),
        "both_empty": sum(a[k][2] == b[k][2] == 0 for k in keys),
        "both_missed": sum(a[k][1] == b[k][1] == 0 for k in keys),
        "both_below_half": sum(
            all(4 * h < t + p for t, h, p in (a[k], b[k])) for k in keys
        ),
        "mean_dice_loss_points": {
            seed: {"missing": loss(rows, 0), "extra": loss(rows, 2)}
            for seed, rows in (("42", a), ("7", b))
        },
    }


if __name__ == "__main__":
    from .growth_calibration_results import run

    print(
        json.dumps(
            {
                name: {
                    group: compare(pairs, group)
                    for group in ("logical_anomalies", "structural_anomalies")
                }
                for name, pairs in run(Path("."), return_rows=True).items()
            },
            indent=2,
        )
    )
