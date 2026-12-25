"""Audit weak landmark replacements against all standalone detector decisions."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .surface_envelope_results import compare as surface
from .verified_pair_results import validate


def compare(prior, record):
    if prior.keys() != record["images"].keys():
        raise ValueError("Different photo coverage")
    limits = record["limits"]
    if set(limits) != {"hidden", "intact"} or not math.isfinite(record["minimum"]):
        raise ValueError("Invalid models")
    rows = {"before": prior}
    for model, (low, high) in limits.items():
        if not math.isfinite(low + high):
            raise ValueError("Invalid calibration")
        for mode in ("low", "mid", "high"):
            rows[model + "_" + mode] = prior.copy()
    for k, (t, strength, options) in record["images"].items():
        validate(prior[k], t)
        if not math.isfinite(strength) or set(options) != (
            set(limits) if strength < record["minimum"] else set()
        ):
            raise ValueError("Inconsistent trigger")
        for model, (score, h, p) in options.items():
            validate([t, h, p], t)
            if not math.isfinite(score) or not p:
                raise ValueError("Invalid response")
            low, high = limits[model]
            for mode, value in [
                ("low", low),
                ("mid", (low + high) / 2),
                ("high", high),
            ]:
                if score > value:
                    rows[model + "_" + mode][k] = [t, h, p]
    return rows


def run(root, archive):
    base = json.loads(
        (root / "normal_parts_shared_composition_results.json").read_text()
    )
    envelope = json.loads(
        (root / "normal_parts_surface_envelope_results.json").read_text()
    )
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if base.keys() != data.keys():
        raise ValueError("Missing seed")
    out = {}
    for s, products in base.items():
        (mobile,) = [p for p, v in products.items() if v["route"] == "mobile"]
        prior = {
            p: surface(r["images"], envelope[s][p])["global_fallback"]
            for p, r in products.items()
        }
        result = compare(prior[mobile], data[s])
        out[s] = {}
        for mode, rows in result.items():
            total = {
                k.replace("/", f"/{p}/", 1): v
                for p, values in (prior | {mobile: rows}).items()
                for k, v in values.items()
            }
            out[s][mode] = {
                "mobile": summarize(rows),
                "overall": summarize(total),
                "changed": [k for k, v in rows.items() if v != prior[mobile][k]],
            }
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_hidden_anchor_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
