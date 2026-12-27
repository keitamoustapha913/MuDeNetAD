"""Compare spatially normalized support against raw connected mass."""

import sys
from pathlib import Path

from .masked_mosaic_results import describe, fill_silent, pooled, read


def report(data, reference):
    if data.keys() != reference.keys():
        raise ValueError("Different products")
    for kind in ("raw", "standard"):
        for head in ("location", "relation", "either"):
            key = kind + "_" + head
            rows = {}
            for name, record in data.items():
                empty = {
                    k: [t, 0, 0] for k, (t, _) in reference[name]["images"].items()
                }
                rows[name] = fill_silent(empty, record, key)
                if head == "either":
                    print(name, describe(rows[name]))
            print(key, describe(pooled(rows)))


if __name__ == "__main__":
    reference = read(Path("normal_parts_ring_exchange.json.xz"))
    for path in sys.argv[1:] or (
        "normal_parts_mosaic_mass_42.xz",
        "normal_parts_mosaic_mass_7.xz",
    ):
        data = read(Path(path))
        for mode in ("local", "context"):
            print(path, mode)
            report(data[mode], reference)
