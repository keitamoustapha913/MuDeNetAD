"""Audit alarms and the overlap available before applying a healthy cutoff."""

import json
import math
from pathlib import Path

from material_likelihood_report import reference


def audit(data, expected):
    name, seed, (radius, n, held, limits, rows) = data
    if (
        radius <= 0
        or min(n, held) <= 0
        or rows.keys() != expected.keys()
        or len(limits) != 2
    ):
        raise ValueError("Unexpected coverage")
    for mode, limit in enumerate(limits):
        if not 0 <= limit <= 1:
            raise ValueError("Invalid cutoff")
        healthy = []
        touched = []
        accepted = {}
        details = {}
        for key, options in rows.items():
            value, actual, all_regions = options[mode]
            if (
                not math.isfinite(value)
                or not 0 <= value <= 1
                or bool(actual[2]) != (value > limit)
            ):
                raise ValueError("Miscalibrated alarm")
            for t, h, p in (actual, all_regions):
                if t != expected[key] or not 0 <= h <= min(t, p):
                    raise ValueError("Annotation mismatch")
            if not 0 <= all_regions[1] - actual[1] <= all_regions[2] - actual[2]:
                raise ValueError("Invalid containment")
            if not actual[0]:
                healthy.append(value)
                continue
            if all_regions[1]:
                touched.append(key)
            if actual[2]:
                accepted[key] = actual
            details[key] = [round(value / limit, 3) if limit else None, all_regions[1]]
        yield (
            name,
            seed,
            mode,
            len(healthy),
            sum(x > limit for x in healthy),
            len(touched),
            accepted,
            details,
        )


if __name__ == "__main__":
    refs = reference()
    for seed in (42, 7, 13, 29):
        data = json.loads(Path(f"surface_peers_{seed}.txt").read_text())
        if data[1] != seed:
            raise ValueError("Wrong fit")
        for row in audit(data, refs[data[0]]):
            print(*row)
