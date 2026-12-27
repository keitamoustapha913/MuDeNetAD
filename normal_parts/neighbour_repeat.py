"""Cross fresh endpoint fits with both frozen baselines."""

import json
import lzma
import sys
from pathlib import Path

from .flank_results import read
from .neighbour_results import previous, replay, report

if __name__ == "__main__":
    path = Path("normal_parts_neighbour_fresh.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        extent = read(Path("normal_parts_mobile_extent.xz"))[seed]
        for fit in ("13", "31"):
            if len(sys.argv) > 1:
                records[fit] = {
                    n: read(Path(sys.argv[1]) / f"{n}{fit}.xz") for n in extent
                }
            out = replay(rows, records[fit], extent, refit=True)
            report(seed, rows, out, fit)
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
