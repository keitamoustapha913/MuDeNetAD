"""Audit unchanged controls, then compare the ordering of calibration and rejection."""

import json
import lzma
import sys
from math import isfinite
from pathlib import Path

from .context_calibration import reliable
from .luster_results import baseline, describe, fill_silent, pooled, read
from .paired_context_results import ARCHIVE as PRIOR
from .paired_context_results import verify

ARCHIVE = Path("normal_parts_context_calibration.json.xz")


def variant(record, kind):
    prefix = kind + "_"
    return {
        "images": {
            k: [
                t,
                {
                    n.removeprefix(prefix): v
                    for n, v in opts.items()
                    if n.startswith(prefix)
                },
            ]
            for k, (t, opts) in record["images"].items()
        }
    }


def audit(record, prior):
    if len(record["limits"]) != 2 or len(prior["limits"]) != 2:
        raise ValueError("Missing calibration pair")
    for (old, new, n), prev in zip(record["limits"], prior["limits"], strict=True):
        if not (old == prev["average"] and 0 <= new <= old and n >= 0):
            raise ValueError("Calibration changed")
    old = variant(record, "original")
    if old["images"] != prior["images"]:
        raise ValueError("Earlier proposals changed")
    current = variant(record, "limit")
    verify(current)
    if record["scores"].keys() != record["images"].keys():
        raise ValueError("Incomplete scores")
    for k, scores in record["scores"].items():
        if len(scores) != 2 or not all(isfinite(a) and isfinite(b) for a, b in scores):
            raise ValueError("Invalid scores")
        for i, kind in enumerate(("original", "limit")):
            if kind + "_primary" in record["images"][k][1] and not all(
                z > 0 and mass > limit[i]
                for (mass, z), limit in zip(scores, record["limits"], strict=True)
            ):
                raise ValueError("Mask lacks pair confirmation")


def filtered(record, odds):
    return {
        "images": {
            k: [t, v if reliable(record["scores"][k], record["limits"], odds) else {}]
            for k, (t, v) in record["images"].items()
        }
    }


def compare(rows, data, offset):
    for mode in (
        "original_primary",
        "limit_primary",
        "limit_secondary",
        "limit_intersection",
        "limit_union",
        "odds1",
        "odds2",
        "odds4",
    ):
        new = {
            key: fill_silent(
                old, filtered(data[f"{key}_{offset}"], int(mode[-1])), "limit_primary"
            )
            if mode.startswith("odds")
            else fill_silent(old, data[f"{key}_{offset}"], mode)
            for key, old in rows.items()
        }
        scores = {name: describe(r) for name, r in new.items()}
        passed = sum(
            value > cut
            for row in scores.values()
            for value, cut in zip(row[:3], (80, 85, 80), strict=True)
        )
        print(offset, mode, passed, describe(pooled(new)), scores["breakfast_box"])
        if mode in ("limit_primary", "odds2"):
            for name, r in new.items():
                changed = {k: v for k, v in r.items() if v != rows[name][k]}
                if changed:
                    print(name, changed)


if __name__ == "__main__":
    prior = read(PRIOR)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        data = {key: read(folder / (key + ".xz")) for key in prior}
    else:
        data = read(ARCHIVE)
    for k, rec in prior.items():
        audit(data[k], rec)
    for group in (1042, 42):
        rows = baseline(group)
        for offset in (0, 1000):
            compare(rows, data, offset)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(data, f, allow_nan=False)
