"""Audit local count proposals on clean and logically defective images."""

import argparse
import json
from pathlib import Path

from .landmark_contrast_results import metrics
from .mass_count_check import eligible
from .neural_cut_results import run as previous
from .verified_pair_results import validate

METHODS = tuple(
    a + "_" + b for a in ("neural", "threshold") for b in ("whole", "once", "repeat")
)


def compare(prior, record, allowed):
    rows = {name: prior.copy() for name in ("before", "divider", *METHODS)}
    if not allowed:
        if record is not None:
            raise ValueError("Another route already selected")
        return rows
    if record == {"abstain": True}:
        return rows
    if not record or record["images"].keys() != prior.keys():
        raise ValueError("Incomplete evaluation")
    for key, (t, maps) in record["images"].items():
        if not maps.keys() <= set(METHODS) | {"divider"}:
            raise ValueError("Unknown proposal")
        validate(prior[key], t)
        for h, p in maps.values():
            validate([t, h, p], t)
        for name in ("divider", *METHODS):
            rows[name][key] = [t, *maps.get(name, maps.get("divider", [0, 0]))]
    return rows


def run(root, archive, *, return_rows=False):
    path = root / "normal_parts_neural_cut_results.json"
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
            rows = compare(prior, data[s][product], eligible(root, s, product))
            if return_rows:
                out[s][product] = rows["neural_repeat"]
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
        default=Path("normal_parts_mass_count_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
