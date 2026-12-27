"""Standalone logical and structural scores with no inherited predictions."""

import sys
from pathlib import Path

from .masked_mosaic_results import describe, fill_silent, pooled, read


def compare(records, control):
    if records.keys() != control.keys():
        raise ValueError("Different collection coverage")
    for axis in ("single", "learned"):
        for method in ("support", "local"):
            for count in (1, 4, 8):
                mode = f"{axis}_{method}{count}"
                rows = {}
                for name, r in records.items():
                    empty = {
                        k: [t, 0, 0] for k, (t, _) in control[name]["images"].items()
                    }
                    rows[name] = fill_silent(empty, r, mode)
                print(mode, describe(pooled(rows)), describe(rows["screw_bag"]))


if __name__ == "__main__":
    data = read(Path(sys.argv[1] if len(sys.argv) > 1 else "normal_parts_conserved.xz"))
    original = read(Path("normal_parts_ring_exchange.json.xz"))
    for seed, records in data.items():
        print(seed)
        compare(records, original)
