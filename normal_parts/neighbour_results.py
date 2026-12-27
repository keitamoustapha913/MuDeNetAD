"""Measure the effect of excluding competing landmarks on all five collections."""

import json
import lzma
import sys
from pathlib import Path

from .flank_results import read, validate
from .neighbour import choose
from .recount_results import report
from .shortfall_results import current as previous


def replay(rows, data, extent, mode="full", *, refit=False):
    if data.keys() != extent.keys():
        raise ValueError("Different paired collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        ref = extent[n]
        if not refit and r["evidence"] != ref["evidence"]:
            raise ValueError("Different learned length model")
        if not rows[n].keys() == r["images"].keys() == ref["images"].keys():
            raise ValueError("Different photo sets")
        for k, (truth, opts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if ref["images"][k][0] != truth or not opts.keys() <= {
                "spare",
                "backward",
                "small",
                "full",
                "large",
                "overrun",
            }:
                raise ValueError("Unexpected proposal or reference")
            for v in opts.values():
                validate([truth, *v], truth)
            key = choose(old[2], {name: v[1] for name, v in opts.items()}, mode)
            if key:
                out[n][k] = [truth, *opts[key]]
    return out


def current(seed):
    return replay(
        previous(seed),
        read(Path("normal_parts_neighbour.xz"))[seed],
        read(Path("normal_parts_mobile_extent.xz"))[seed],
    )


if __name__ == "__main__":
    path = Path("normal_parts_neighbour.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        extent = read(Path("normal_parts_mobile_extent.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in extent
            }
        for mode in (
            "spare",
            "backward",
            "replace",
            "empty",
            "small",
            "large",
            "direction",
            "overrun",
            "full",
        ):
            report(seed, rows, replay(rows, records[seed], extent, mode), mode)
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
