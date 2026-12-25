"""Audit excess-pair decisions against the shared detector and archived counts."""

import argparse
import json
import math
from pathlib import Path

from .dual_inventory_results import run as previous
from .landmark_contrast_results import metrics
from .verified_pair_results import validate

METHODS = (
    "prior",
    "combined",
    *(k + suffix for k in ("raw", "verified") for suffix in ("", "_core", "_strict")),
)


def compare(prior, base, record):
    rows = {m: prior.copy() for m in METHODS}
    if base is None or base["axis"] is None:
        if record is not None:
            raise ValueError("Unexpected pair")
        return rows
    expected = {
        k
        for k, (_, maps) in base["images"].items()
        if not {"restore", "short"}.intersection(maps)
    }
    limits = record["limits"]
    if (
        record["images"].keys() != expected
        or set(limits) != {"raw", "verified"}
        or not all(map(math.isfinite, limits.values()))
    ):
        raise ValueError("Invalid pair coverage or limits")
    for key, (t, scores, maps) in record["images"].items():
        if (
            scores.keys() != limits.keys()
            or not all(map(math.isfinite, scores.values()))
            or prior[key][0] != t
        ):
            raise ValueError("Inconsistent scores or truth")
        if (
            "verified_strict" in maps
            and maps.get("combined") != maps["verified_strict"]
        ):
            raise ValueError("Missing or altered strict prediction")
        for mode, (h, p) in maps.items():
            name = "verified" if mode == "combined" else mode.split("_")[0]
            if (
                mode not in METHODS[1:]
                or scores[name] <= limits[name]
                or not p
                or name not in maps
            ):
                raise ValueError("Unsupported surplus")
            validate([t, h, p], t)
            if mode.endswith("_strict") and maps[name] != [h, p]:
                raise ValueError("Changed strict mask")
            if mode.endswith("_core") and (h > maps[name][0] or p > maps[name][1]):
                raise ValueError("Invalid nested mask")
            rows[mode][key] = [t, h, p]
    return rows


def run(root, archive, *, return_rows=False):
    path = root / "normal_parts_dual_inventory_results.json"
    baseline = previous(root, path, return_rows=True)
    base = json.loads(path.read_text())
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
                out[s][product] = rows["combined"]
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
        default=Path("normal_parts_rank_surplus_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
