"""Verify direct peer inspection against the controlled comparison."""

import json
import math
from pathlib import Path

from material_likelihood_report import reference
from surface_peers_report import audit


def checked(data, expected, original=None):
    product, seed, (size, limit, adjusted, alerts) = data
    if (
        size != len(expected)
        or not alerts.keys() <= expected.keys()
        or not all(math.isfinite(x) for x in (limit, adjusted))
    ):
        raise ValueError("Invalid coverage or calibration")
    if original is not None:
        list(audit(original, expected))
        if original[:2] != [product, seed] or original[2][3][1] != limit:
            raise ValueError("Different initial fit")
        prior = {k: v[1][1] for k, v in original[2][-1].items() if v[1][1][2]}
        if prior != {k: v[0] for k, v in alerts.items() if v[0][2]}:
            raise ValueError("Different direct decisions")
    if any(
        len(options) != 2 or not any(row[2] for row in options)
        for options in alerts.values()
    ):
        raise ValueError("Incomplete alert")
    for mode in range(2):
        healthy = 0
        hits = {}
        for k, options in alerts.items():
            n, h, p = options[mode]
            if n != expected[k] or not 0 <= h <= min(n, p):
                raise ValueError("Invalid counts")
            if p and not n:
                healthy += 1
            if p and n:
                hits[k] = round(200 * h / (n + p), 2)
        yield seed, mode, healthy, hits


if __name__ == "__main__":
    refs = reference()
    for first, second in ((42, 11), (7, 23), (13, 37), (29, 53)):
        rows = list(
            map(
                json.loads,
                Path(f"surface_peers_live_{first}.txt").read_text().splitlines(),
            )
        )
        original = json.loads(Path(f"surface_peers_{first}.txt").read_text())
        for data, seed in zip(rows, (first, second), strict=True):
            if data[:2] != [original[0], seed]:
                raise ValueError("Different seed pair")
            for row in checked(
                data, refs[data[0]], original if seed == first else None
            ):
                print(*row)
