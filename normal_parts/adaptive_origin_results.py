"""Validate normal region selection and compare missing and misplaced materials."""

import argparse
import json
from pathlib import Path

from .adaptive_origin import choose
from .landmark_contrast_results import metrics
from .rank_surplus_results import run as previous
from .verified_pair_results import validate

METHODS = ("prior", "local", "missing", "both", "whole", "fill")


def compare(prior, record):
    rows = {m: prior.copy() for m in METHODS}
    candidates = {int(k): v for k, v in record["candidates"].items()}
    if set(candidates) != set(range(2, 9)) or any(
        len(v["variable"]) != k
        or len(v["sizes"]) != k
        or min(v["sizes"]) <= 0
        or not 0 <= v["agreement"] <= 1
        for k, v in candidates.items()
    ):
        raise ValueError("Invalid normal partitions")
    selected = choose(candidates)
    if record["selected"] != selected:
        raise ValueError("Inconsistent region selection")
    if selected is None:
        if "images" in record:
            raise ValueError("Unexpected proposals")
        return rows
    if record["images"].keys() != prior.keys():
        raise ValueError("Different image set")
    for key, (t, maps) in record["images"].items():
        if t != prior[key][0] or not maps.keys() <= {
            "local",
            "missing",
            "both",
            "whole",
        }:
            raise ValueError("Different image or method")
        for mode, (h, p) in maps.items():
            validate([t, h, p], t)
            if not p:
                raise ValueError("Empty proposal")
            rows[mode][key] = [t, h, p]
        for j in (0, 1):
            area = sum(maps.get(k, [0, 0])[j] for k in ("local", "missing"))
            if (
                area != maps.get("both", [0, 0])[j]
                or area > maps.get("whole", [0, 0])[j]
            ):
                raise ValueError("Inconsistent region union")
        if not prior[key][2]:
            rows["fill"][key] = rows["both"][key]
    return rows


def run(root, archive):
    path = root / "normal_parts_rank_surplus_results.json"
    baseline = previous(root, path, return_rows=True)
    base = baseline
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        data[s].keys() != b.keys() for s, b in base.items()
    ):
        raise ValueError("Incomplete evaluation")
    out = {}
    for s, products in baseline.items():
        total = {}
        out[s] = {}
        for product, prior in products.items():
            rows = compare(prior, data[s][product])
            out[s][product] = {m: metrics(r) for m, r in rows.items()}
            for mode, r in rows.items():
                total.setdefault(mode, {}).update(
                    {(product, k): v for k, v in r.items()}
                )
        out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_adaptive_origin_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
