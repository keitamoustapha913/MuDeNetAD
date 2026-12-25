"""Compare complete live detector fits with the previous component replay."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .separate_body_results import compare
from .surface_envelope_results import compare as fuse
from .verified_pair_results import validate


def expected(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("shared_composition")
    surface = load("surface_envelope")
    trigger = load("hidden_anchor")
    old = load("orphan_body")
    new = load("separate_body")
    for s, products in base.items():
        for p, r in products.items():
            signals = surface[s][p]
            rows = fuse(r["images"], signals)["global_fallback"]
            if r["route"] == "mobile":
                rows = compare(
                    rows,
                    trigger[s],
                    signals["images"],
                    old[s],
                    new[s]["body"],
                    new[s]["guard"],
                )["separated_surface"]
            r["images"] = rows
    return base


def audit(record, reference):
    if (
        record["route"] != reference["route"]
        or record["images"].keys() != reference["images"].keys()
    ):
        raise ValueError("Different strategy or image coverage")
    changes = []
    for key, row in record["images"].items():
        old = reference["images"][key]
        validate(row, old[0])
        if row != old:
            changes.append(key)
    return {"changed": changes, **summarize(record["images"])}


def run(root, archive):
    base = expected(root)
    data = (
        {
            s: {
                p: json.loads((archive / f"{s}-{p}.json").read_text()) for p in products
            }
            for s, products in base.items()
        }
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        v.keys() != base[s].keys() for s, v in data.items()
    ):
        raise ValueError("Incomplete evaluation")
    out = {}
    for s, products in data.items():
        out[s] = {p: audit(r, base[s][p]) for p, r in products.items()}
        out[s]["overall"] = summarize(
            {
                k.replace("/", f"/{p}/", 1): v
                for p, r in products.items()
                for k, v in r["images"].items()
            }
        )
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_body_refit_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
