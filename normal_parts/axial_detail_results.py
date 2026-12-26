"""Audit repeated-component extensions against the full erasure detector."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate

LEVELS = ("0.9", "0.98", "1.0")
EXTENTS = ("wide", "core", "tight")


def compare(prior, counts, record):
    if prior.keys() != record["images"].keys() or prior.keys() != counts.keys():
        raise ValueError("Incomplete coverage")
    limits = record["limits"]
    if (
        set(limits) != set(LEVELS)
        or sorted(limits.values()) != [limits[q] for q in LEVELS]
        or not all(math.isfinite(x) and x >= 0 for x in limits.values())
    ):
        raise ValueError("Invalid normal thresholds")
    if type(record["end"]) is not int or not 16 <= record["end"] < 64:
        raise ValueError("Invalid learned extent")
    names = [e + "_" + q for e in EXTENTS for q in LEVELS]
    out = {
        m + "_" + p: prior.copy() for m in names for p in ("empty", "surface", "always")
    }
    out["before"] = prior
    for k, (t, proposals) in record["images"].items():
        validate(prior[k], t)
        truth, original, _, _ = counts[k]
        validate([truth, *original], t)
        if not proposals.keys() <= set(names):
            raise ValueError("Unknown proposal")
        for extent in EXTENTS:
            last = None
            for q in LEVELS:
                name = extent + "_" + q
                pair = proposals.get(name, [0, 0])
                validate([t, *pair], t)
                h, p = pair
                if p and last is not None and pair != last:
                    raise ValueError("Higher threshold changed the mask")
                last = pair
                if extent != "wide":
                    outer = EXTENTS[EXTENTS.index(extent) - 1] + "_" + q
                    a, b = proposals.get(outer, [0, 0])
                    if not 0 <= a - h <= b - p:
                        raise ValueError("Inconsistent extent counts")
                if p:
                    out[name + "_always"][k] = [t, h, p]
                    if not original[1]:
                        out[name + "_surface"][k] = [t, h, p]
                    if not prior[k][2]:
                        out[name + "_empty"][k] = [t, h, p]
    return {
        m: dict(summarize(rows), changed=[k for k in rows if rows[k] != prior[k]])
        for m, rows in out.items()
    }


def run(root, archive):
    base = read(root / "normal_parts_erasure_live.json.xz")
    counts = read(root / "normal_parts_recolored_parts_results.json.xz")
    data = (
        {s: read(archive / f"{s}.json.xz") for s in base}
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys() or base.keys() != counts.keys():
        raise ValueError("Missing fit")
    reports = {
        s: compare(prior["images"], counts[s]["images"], data[s])
        for s, prior in base.items()
    }
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_axial_detail_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
