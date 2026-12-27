"""Measure standalone performance without inheriting any earlier detections."""

import sys
from pathlib import Path

import numpy as np

from .ring_exchange_results import describe, fill_silent, pooled, read


def evaluate(data, reference):
    if data.keys() != reference.keys():
        raise ValueError("Product coverage changed")
    for key in ("location", "relation", "either"):
        rows = {}
        for name, record in data.items():
            empty = {k: [t, 0, 0] for k, (t, _) in reference[name]["images"].items()}
            rows[name] = fill_silent(empty, record, key)
            if key == "either":
                delta = np.array(record["effect"])
                print(
                    name,
                    len(delta),
                    round(delta.mean(), 5),
                    int((delta > 0).sum()),
                    describe(rows[name]),
                )
        print(key, describe(pooled(rows)))


if __name__ == "__main__":
    reference = read(Path("normal_parts_ring_exchange.json.xz"))
    for path in sys.argv[1:] or (
        "normal_parts_masked_mosaic_42.xz",
        "normal_parts_masked_mosaic_7.xz",
    ):
        data = read(Path(path))
        for mode in ("local", "context"):
            print(path, mode)
            evaluate(data[mode], reference)
