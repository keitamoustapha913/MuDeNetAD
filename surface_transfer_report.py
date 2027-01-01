"""Verify the refitted control and report alarms plus healthy score ranks."""

import json
import math
from pathlib import Path

from material_likelihood_report import reference


def audit(data, expected, baseline):
    product, seed, (radius, modes, limits, rows) = data
    old_product, old_seed, (old_radius, _, _, old_limits, old_rows) = baseline
    if (
        (product, seed, radius) != (old_product, old_seed, old_radius)
        or expected.keys() != rows.keys()
        or old_rows.keys() != rows.keys()
    ):
        raise ValueError("Different photographs or surface")
    if (
        modes != ["curve", "dent", "transfer"]
        or len(limits) != 3
        or limits[0] != old_limits[1]
    ):
        raise ValueError("Unexpected configuration")
    for k, options in rows.items():
        if len(options) != 3 or options[0] != old_rows[k][1][:2]:
            raise ValueError("Different refitted control")
    for i, (mode, limit) in enumerate(zip(modes, limits, strict=True)):
        healthy = []
        alarms = {}
        if not 0 < limit <= 1:
            raise ValueError("Invalid cutoff")
        for key, row in rows.items():
            value, (n, h, p) = row[i]
            if (
                n != expected[key]
                or not 0 <= h <= min(n, p)
                or not math.isfinite(value)
                or not 0 <= value <= 1
                or bool(p) != (value > limit)
            ):
                raise ValueError("Invalid decision")
            if n == 0:
                healthy.append(value)
            elif p:
                alarms[key] = round(200 * h / (n + p), 2)
        ranks = {
            k: sum(v >= rows[k][i][0] for v in healthy)
            for k, n in expected.items()
            if n
        }
        yield seed, mode, len(healthy), sum(v > limit for v in healthy), alarms, ranks


if __name__ == "__main__":
    refs = reference()
    for seed in (42, 7, 13, 29):
        data, baseline = [
            json.loads(Path(f"surface_{tag}_{seed}.txt").read_text())
            for tag in ("transfer", "peers")
        ]
        if data[1] != seed:
            raise ValueError("Unexpected seed")
        for row in audit(data, refs[data[0]], baseline):
            print(*row)
