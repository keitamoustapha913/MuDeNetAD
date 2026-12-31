"""Summarize diagnostic shape capacity with one vote per defective image."""

import json
import sys
from pathlib import Path

import numpy as np


def audit(reference, results):
    expected = {}
    for line in reference.read_text().splitlines()[1:]:
        product, key, n, _, _ = line.split()
        if int(n):
            expected.setdefault(product, set()).add(key)
    reports = list(map(json.loads, results.read_text().splitlines()))
    if len(reports) != len(expected) or set(dict(reports)) != set(expected):
        raise ValueError("Invalid product coverage")
    out = {}
    for product, rows in reports:
        if set(rows) != expected[product]:
            raise ValueError("Missing or unexpected annotation")
        out[product] = {}
        for group in ("logical_anomalies", "structural_anomalies"):
            values = np.array([v for k, v in rows.items() if k.startswith(group + "/")])
            if (
                values.shape[1:] != (2, 2, 2)
                or not np.isfinite(values).all()
                or values.min() < 0
                or values.max() > 100
                or (values[..., 0] > values[..., 1] + 1e-8).any()
            ):
                raise ValueError(
                    "Invalid diagnostic or nonmonotone partition refinement"
                )
            out[product][group] = {
                "images": len(values),
                "mean": values.mean(0).tolist(),
            }
    return out


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
