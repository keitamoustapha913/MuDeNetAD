"""Recount calibration controls and compare held-out scores with the earlier fit."""

import argparse
import json
import lzma
from pathlib import Path

from .consensus_results import expected
from .logical_scan_results import summarize
from .patch_agreement_results import SOURCES
from .verified_pair_results import validate


def subset(small, large):
    for image, (_, hits, area) in small.items():
        _, ph, pp = large.get(image, [0, 0, 0])
        if hits > ph or area - hits > pp - ph:
            raise ValueError("Expanded mask after restriction")


def audit(record, base, prior):
    limits = record["limits"]
    changes = record["changes"]
    rules = ("held", "all", "tail")
    sources = (*SOURCES, "guard", "interior")
    keys = {f"{k}_{n}" for k in sources for n in rules}
    if changes.keys() != keys or limits.keys() != keys:
        raise ValueError("Missing controls")
    for k in SOURCES:
        if (
            prior["limits"][k + "_7"] != limits[k + "_held"]
            or prior["changes"][k + "_positive"] != changes[k + "_held"]
        ):
            raise ValueError("Different held-out results")
    for delta in changes.values():
        for image, counts in delta.items():
            validate(counts, base[image][0])
            if not counts[2] or base[image][2]:
                raise ValueError("Invalid fallback")
    for name in sources:
        held, full, tail = [name + "_" + rule for rule in rules]
        if not limits[held] <= limits[full] <= limits[tail]:
            raise ValueError("Unexpected calibration order")
        subset(changes[tail], changes[full])
        subset(changes[full], changes[held])
    for rule in rules:
        if limits["guard_" + rule] != limits["average_" + rule]:
            raise ValueError("Different guard calibration")
        subset(changes["guard_" + rule], changes["average_" + rule])
    return {
        "prior": summarize(base),
        **{k: summarize(base | v) for k, v in changes.items()},
    }


def collect(folder, root):
    base, _ = expected(root)
    prior = json.loads((root / "normal_parts_patch_agreement_results.json").read_text())
    result = {}
    for name, pairs in base.items():
        result[name] = {}
        for seed, rows in pairs.items():
            with lzma.open(folder / f"{name}_{seed}.xz", "rt") as stream:
                record = json.load(stream)
            reports = record.pop("reports")
            if reports != audit(record, rows, prior[name][seed]):
                raise ValueError(f"Inconsistent reports for {name}/{seed}")
            record["report"] = reports["guard_tail"]
            result[name][seed] = record
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(
        json.dumps(
            collect(args.folder, args.root), separators=(",", ":"), allow_nan=False
        )
    )
