"""Reconcile freshly measured overlap with the archived five-product replay."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

from .evidence_context_results import verify
from .logical_scan_results import summarize
from .verified_pair_results import validate


def expected(root):
    ref = json.loads((root / "normal_parts_evidence_context_results.json").read_text())
    rows = verify(ref, root)
    replay = json.loads((root / "normal_parts_axis_consensus_results.json").read_text())
    active = {
        name for name, runs in ref.items() if all("images" in r for r in runs.values())
    }
    if len(active) != 1:
        raise ValueError("The paired replay covers exactly one mobile route")
    mobile = rows[next(iter(active))]
    if replay.keys() != mobile.keys():
        raise ValueError("Missing seed")
    for seed, record in replay.items():
        base = mobile[seed]
        if summarize(base) != record["reports"]["prior"]:
            raise ValueError("Different input")
        for key, counts in record["changes"]["short"].items():
            validate(counts, base[key][0])
            if base[key][2] or not counts[2]:
                raise ValueError("Invalid fallback")
            base[key] = counts
        if summarize(base) != record["reports"]["short"]:
            raise ValueError("Different output")
    return rows, active


def compare(actual, expected_rows, active):
    if actual["active"] is not active:
        raise ValueError("Unexpected route")
    images = actual["images"]
    if images.keys() != expected_rows.keys():
        raise ValueError("Different test coverage")
    for key, counts in images.items():
        validate(counts, expected_rows[key][0])
        if counts != expected_rows[key]:
            raise ValueError(f"{key} measured {counts}, expected {expected_rows[key]}")
    data = json.dumps(images, sort_keys=True, separators=(",", ":")).encode()
    return {
        "active": active,
        "size": len(images),
        "counts_sha256": hashlib.sha256(data).hexdigest(),
        "report": summarize(dict(sorted(images.items()))),
    }


def collect(directory, root):
    expected_rows, active = expected(root)
    result = {}
    for name, pairs in expected_rows.items():
        result[name] = {}
        for seed, rows in pairs.items():
            with lzma.open(directory / f"{name}_{seed}.xz", "rt") as stream:
                fresh = json.load(stream)
            try:
                result[name][seed] = compare(fresh, rows, name in active)
            except ValueError as exc:
                raise ValueError(f"{name}/{seed} {exc}") from exc
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(
        json.dumps(
            collect(args.directory, args.root), separators=(",", ":"), allow_nan=False
        )
    )
