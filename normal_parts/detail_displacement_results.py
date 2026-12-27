"""Verify the refitted detail classifier before evaluating nearby matches."""

import sys
from pathlib import Path

from .fixed_detail_results import compare, read


def audit(data, control):
    if data.keys() != control.keys():
        raise ValueError("Different seeds")
    for seed, products in data.items():
        if products.keys() != control[seed].keys():
            raise ValueError("Different products")
        for name, record in products.items():
            prior = control[seed][name]
            if record["images"].keys() != prior["images"].keys():
                raise ValueError("Different images")
            for mode, limit in prior["limits"].items():
                if limit != record["limits"][mode]:
                    raise ValueError("Different threshold")
                for k, (t, opts) in record["images"].items():
                    old, ref = prior["images"][k]
                    if t != old or opts.get(mode) != ref.get(mode):
                        raise ValueError("Different control masks")


if __name__ == "__main__":
    data = read(
        Path(
            sys.argv[1] if len(sys.argv) > 1 else "normal_parts_detail_displacement.xz"
        )
    )
    audit(data, read(Path("normal_parts_fixed_detail.xz")))
    original = read(Path("normal_parts_signed_quantity.xz"))
    for seed, records in data.items():
        print(seed)
        compare(
            records,
            original[seed],
            [
                n + s
                for n in ("half", "absent")
                for s in ("", "_confirmed", "_expanded", "_core")
            ],
        )
