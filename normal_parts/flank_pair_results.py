"""Audit agreement after removing normal spatial responses."""

import argparse
import json
import lzma
import math
from pathlib import Path

from .flank_pair import accepts
from .flank_results import previous, read, validate


def replay(rows, data, mode="both", common=False):
    if data.keys() != rows.keys():
        raise ValueError("Different products")
    out = {n: d.copy() for n, d in rows.items()}
    for n, d in rows.items():
        images = data[n]["images"]
        if not {k for k, v in d.items() if not v[2]} <= images.keys() <= d.keys():
            raise ValueError("Incomplete empty prediction set")
        for k, (truth, ratios, pairs) in images.items():
            validate(d[k], truth)
            if len(ratios) != 2 or not all(math.isfinite(x) and x >= 0 for x in ratios):
                raise ValueError("Invalid response")
            union, intersection = pairs
            for pair in pairs:
                validate([truth, *pair], truth)
            if any(a > b for a, b in zip(intersection, union, strict=True)):
                raise ValueError("Invalid overlap")
            if accepts(ratios, intersection[1], d[k][2], mode):
                out[n][k] = [truth, *(intersection if common else union)]
    return out


if __name__ == "__main__":
    from .five_product_audit import audit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    path = Path(
        "normal_parts_flank_fresh.xz" if args.fresh else "normal_parts_flank_pair.xz"
    )
    for seed in ("42", "7"):
        rows = previous(seed)
        if seed == "42":
            data = (
                {n: read(args.folder / f"{n}.xz") for n in rows}
                if args.folder is not None
                else read(path)
            )
        for mode, common in (
            ("either", False),
            ("geometric", False),
            ("both", True),
            ("both", False),
        ):
            out = replay(rows, data, mode, common)
            print(
                seed,
                mode,
                common,
                [
                    (n, k, v)
                    for n, d in out.items()
                    for k, v in d.items()
                    if rows[n][k] != v
                ],
            )
            for n, g, result in audit(out):
                if (
                    n == "all"
                    or not result[-1]
                    or (g == "structural_anomalies" and out[n] != rows[n])
                ):
                    print(n, g, result)
    if args.folder is not None:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
