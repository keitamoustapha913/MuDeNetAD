"""Verify the repeated partition fit and measure component-aware replacements."""

import argparse
import json
from pathlib import Path

from .adaptive_origin_results import compare as partition
from .landmark_contrast_results import metrics
from .rank_surplus_results import run as previous
from .verified_pair_results import validate

METHODS = ("base", "open", "strict", "inventory", "consensus", "complete")


def compare(prior, base, record):
    before = partition(prior, base)["both"]
    if any(record[k] != base[k] for k in ("candidates", "selected")):
        raise ValueError("Different normal partition")
    if "images" not in record:
        if "expected" in record:
            raise ValueError("Missing inventory predictions")
        return {m: before.copy() for m in METHODS}
    if (
        base["selected"] is None
        or record["images"].keys() != prior.keys()
        or not record["expected"]
    ):
        raise ValueError("Missing images or inventory")
    rows = {m: prior.copy() for m in METHODS}
    for key, (t, maps) in record["images"].items():
        if maps.get("base") != base["images"][key][1].get("both") or t != prior[key][0]:
            raise ValueError("Changed material prediction")
        if not maps.keys() <= set(METHODS) or (
            "consensus" in maps and maps["consensus"] != maps.get("complete")
        ):
            raise ValueError("Inconsistent replacement")
        for mode, (h, p) in maps.items():
            validate([t, h, p], t)
            if not p:
                raise ValueError("Empty proposal")
            rows[mode][key] = [t, h, p]
    return rows


def run(root, archive, *, return_rows=False):
    path = root / "normal_parts_rank_surplus_results.json"
    baseline = previous(root, path, return_rows=True)
    base = json.loads((root / "normal_parts_adaptive_origin_results.json").read_text())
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
            rows = compare(prior, base[s][product], data[s][product])
            if return_rows:
                out[s][product] = rows["complete"]
                continue
            out[s][product] = {m: metrics(r) for m, r in rows.items()}
            for mode, r in rows.items():
                total.setdefault(mode, {}).update(
                    {(product, k): v for k, v in r.items()}
                )
        if return_rows:
            continue
        out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_origin_inventory_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
