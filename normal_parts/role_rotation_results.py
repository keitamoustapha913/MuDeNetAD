"""Audit predicted angle controls on products with supported appearance groups."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import compare, read
from .patch_compatibility_results import references
from .role_rotation import BINS, select
from .variant_residual_results import arbitrate
from .verified_pair_results import validate

MODES = ("neural", "improved", "restored", "recovered")


def evaluate(prior, data):
    if data["images"].keys() != prior.keys():
        raise ValueError("Missing photograph")
    limits = data["limits"]
    if not limits or any(
        len(row) != 3 or not all(map(math.isfinite, row)) for row in limits
    ):
        raise ValueError("Invalid normal limits")
    variants = {"before": prior}
    for mode in MODES:
        for extent in ("expected", "union"):
            variants[mode + "_" + extent] = prior.copy()
        variants[mode + "_fallback"] = prior.copy()
    for k, (t, proposals) in data["images"].items():
        validate(prior[k], t)
        for j, (row, base, union) in proposals.items():
            if (
                not 0 <= int(j) < len(limits)
                or len(row) != 6
                or not all(map(math.isfinite, row))
                or not 0 < row[3] < BINS
                or not math.isclose(row[2], row[1] - row[5])
            ):
                raise ValueError("Invalid orientation evidence")
            validate([t, *base], t)
            validate([t, *union], t)
            if not 0 <= union[0] - base[0] <= union[1] - base[1]:
                raise ValueError("Region lost in union")
        for mode in MODES:
            chosen = select(proposals, limits, mode)
            if chosen is not None:
                _, base, union = proposals[chosen]
                variants[mode + "_expected"][k] = [t, *base]
                variants[mode + "_union"][k] = [t, *union]
                if not prior[k][2]:
                    variants[mode + "_fallback"][k] = [t, *union]
    return {
        m: dict(summarize(rows), changed=[k for k in rows if rows[k] != prior[k]])
        for m, rows in variants.items()
    }


def run(root, archive):
    base = references(root)
    control = read(root / "normal_parts_patch_compatibility_results.json.xz")
    patch = read(root / "normal_parts_patch_balance_results.json.xz")
    variants = read(root / "normal_parts_variant_residual_results.json.xz")
    data = (
        {s: read(archive / f"{s}.json.xz") for s in base}
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys():
        raise ValueError("Incomplete fits")
    reports = {}
    for s, products in base.items():
        (p,) = [
            p
            for p, d in variants[s].items()
            if d["evidence"]["support"] and d["grouped"] is not None
        ]
        original = products[p]
        prior = compare(original, control[s][p]["local"], patch[s][p])["stable"]
        combined = arbitrate(original, prior, variants[s][p]["grouped"], 0.5)
        reports[s] = evaluate(combined, data[s])
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_role_rotation_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
