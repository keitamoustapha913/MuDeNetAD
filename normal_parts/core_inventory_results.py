"""Audit auxiliary count disagreements without treating them as detector predictions."""

import math
from pathlib import Path

from .patch_balance_results import read


def summarize(rows, expected):
    if rows.keys() != expected:
        raise ValueError("Missing or unexpected images")
    report = {}
    for key, views in rows.items():
        if len(views) != 2 or any(
            v is None or type(v[0]) is not bool or not math.isfinite(v[1]) or v[1] < 0
            for v in views
        ):
            raise ValueError("Invalid count decision")
        split, image = key.rsplit("/", 1)
        group = report.setdefault(
            split, {"images": 0, "original": 0, "center": 0, "both": 0, "uncertain": []}
        )
        group["images"] += 1
        a, b = [changed and confidence >= 0.5 for changed, confidence in views]
        group["original"] += a
        group["center"] += b
        group["both"] += a and b
        if a and views[0][1] < 1 and not b:
            group["uncertain"].append(image)
    return report


if __name__ == "__main__":
    data = read(Path("normal_parts_core_inventory_results.json.xz"))
    live = read(Path("normal_parts_overhang_live.json.xz"))
    if live.keys() != data.keys():
        raise ValueError("Incomplete fits")
    for seed, rows in data.items():
        expected = {"test/" + k for k in live[seed]["breakfast_box"]["images"]}
        expected.update(f"validation/good/{i:03}" for i in range(62))
        print(seed, summarize(rows, expected))
