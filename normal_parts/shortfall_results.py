"""Replay missing-material checks and verify agreement with previous segmentation."""

import json
import lzma
import sys
from pathlib import Path

from .flank_results import read, validate
from .recount_results import current as previous
from .recount_results import report
from .shortfall import accept, floor


def replay(rows, data, extent, agreement, mode="full"):
    if not data.keys() == extent.keys() == agreement.keys():
        raise ValueError("Different eligible collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        scores = extent[n]["images"]
        areas = agreement[n]["images"]
        if not scores.keys() == rows[n].keys() == areas.keys():
            raise ValueError("Different inventory photos")
        if r["images"].keys() != {k for k, v in scores.items() if v[1][0] < 0}:
            raise ValueError("Different weak responses")
        limit = floor(r["cal"], mode)
        for k, (truth, total, hit, pred) in r["images"].items():
            old = rows[n][k]
            if type(total) is not int or total < 0:
                raise ValueError("Invalid material area")
            validate(old, truth)
            validate([truth, hit, pred], truth)
            if (
                areas[k][1]["total"] != total
                or scores[k][0] != truth
                or areas[k][0] != truth
            ):
                raise ValueError("Different segmentation or reference")
            if accept(scores[k][1][0], total, limit, old[2], mode):
                out[n][k] = [truth, hit, pred]
    return out


def sources(seed):
    return [
        read(Path(f"normal_parts_mobile_{name}.xz"))[seed]
        for name in ("extent", "agreement")
    ]


def current(seed):
    return replay(
        previous(seed), read(Path("normal_parts_shortfall.xz"))[seed], *sources(seed)
    )


if __name__ == "__main__":
    path = Path("normal_parts_shortfall.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        extent, agreement = sources(seed)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in extent
            }
        for mode in ("weak", "empty", "fence", "total", "full"):
            report(
                seed, rows, replay(rows, records[seed], extent, agreement, mode), mode
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
