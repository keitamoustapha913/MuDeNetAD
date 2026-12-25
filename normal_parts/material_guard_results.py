"""Audit inventory refinements against the integrated material predictions."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .material_exchange_results import compare
from .material_guard import decision
from .verified_pair_results import validate


def replay(base, prior, data):
    if base.keys() != data["images"].keys() or prior.keys() != base.keys():
        raise ValueError("Different photo coverage")
    limit = data["limit"]
    if not math.isfinite(limit):
        raise ValueError("Invalid classification limit")
    reports = {m: prior.copy() for m in ("before", "vacancy", "clear", "supported")}
    for k, (t, original, event) in data["images"].items():
        validate([t, *original], base[k][0])
        if original[1] and [t, *original] != base[k]:
            raise ValueError("Inventory disagrees with refit")
        if event is None:
            continue
        complete, confidence, count, residual, missing = event
        if (
            not math.isfinite(confidence)
            or type(complete) is not bool
            or type(count) is not int
            or count < 0
            or (complete and missing is not None)
        ):
            raise ValueError("Invalid inventory")
        validate([t, *residual], t)
        if any(a > b for a, b in zip(residual, original, strict=True)):
            raise ValueError("Invalid residual")
        if missing is not None:
            validate([t, *missing], t)
            if any(a > b for a, b in zip(residual, missing, strict=True)):
                raise ValueError("Lost residual")
        if prior[k] != base[k]:
            raise ValueError("Check exchange precedence before replay")
        for mode, rows in reports.items():
            action = decision(
                complete, confidence, limit, residual[1], missing is not None, mode=mode
            )
            if action != "prior":
                rows[k] = [t, *(missing if action == "vacancy" else residual)]
    return reports


def run(root, archive, live=None):
    base = json.loads((root / "normal_parts_body_refit_results.json").read_text())
    exchange = json.loads(
        (root / "normal_parts_material_exchange_results.json").read_text()
    )
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys():
        raise ValueError("Missing seed")
    results = {}
    for s, products in base.items():
        (prior,) = [p["images"] for p in products.values() if p["route"] == "material"]
        before = compare(prior, exchange[s])["calibrated_union"]
        reports = replay(prior, before, data[s])
        if live is not None:
            record = json.loads((live / f"{s}.json").read_text())
            if (
                record["route"] != "material"
                or record["images"] != reports["supported"]
            ):
                raise ValueError(f"Integrated predictions differ at seed {s}")
        results[s] = {
            mode: dict(
                summarize(rows), changed=[k for k in rows if rows[k] != before[k]]
            )
            for mode, rows in reports.items()
        }
    return data if archive.is_dir() else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_material_guard_results.json"),
    )
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
