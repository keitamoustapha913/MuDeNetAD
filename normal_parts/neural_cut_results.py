"""Audit conditional replacements against the fresh context route."""

import argparse
import json
from pathlib import Path

from normal_parts.read_report import read_report

from .context_route_results import run as previous
from .landmark_contrast_results import metrics
from .neural_cut import select, votes
from .verified_pair_results import validate

METHODS = (
    "before",
    "paired",
    "pattern",
    "projected",
    "registered",
    "neural",
    "control",
    "agreement",
    *(f"votes_{i}" for i in range(2, 6)),
)


def support(record, key):
    cuts = record.get("cuts", {}).get(key)
    if cuts is None:
        return 0
    if len(cuts) != 5 or any(type(c) is not int for c in cuts):
        raise ValueError("Invalid strip cuts")
    return votes(cuts, *record["fit"]["learned"][:2])


def compare(prior, record, route):
    rows = {m: prior.copy() for m in METHODS}
    if record is None:
        return rows
    if not route or len(route["links"]) != 1 or "images" not in route:
        raise ValueError("No single validated link")
    images = record["images"]
    for key in record.get("cuts", {}):
        if key not in images or not {"learned", "band"} <= images[key][1].keys():
            raise ValueError("Unsupported strip comparison")
    if {k for k in images if not k.startswith("structural_anomalies/")} != prior.keys():
        raise ValueError("Different context coverage")
    for k, (t, maps) in images.items():
        if not maps.keys() <= {
            "paired",
            "visible",
            "band",
            "registered",
            *record["fit"],
        } or ("registered" in maps and "band" in maps):
            raise ValueError("Inconsistent replacement")
        if k in prior and prior[k][0] != t:
            raise ValueError("Changed truth")
        for h, p in maps.values():
            validate([t, h, p], t)
        if k in prior:
            for mode, r in rows.items():
                key = select(maps, mode, support(record, k))
                if key is not None:
                    r[k] = [t, *maps[key]]
    return rows


def structural_alarms(record, reference):
    """Count logical mask activations on physical damage, separately from Dice."""
    expected = {k for k in reference if k.startswith("structural_anomalies/")}
    if expected != {
        k for k in record["images"] if k.startswith("structural_anomalies/")
    }:
        raise ValueError("Incomplete structural coverage")
    counts = {mode: 0 for mode in METHODS}
    for key in expected:
        t, maps = record["images"][key]
        if t != reference[key]["truth"]:
            raise ValueError("Changed structural truth")
        for mode in METHODS:
            proposal = select(maps, mode, support(record, key))
            counts[mode] += int(maps.get(proposal, reference[key]["path"])[1] > 0)
    return counts


def run(root, archive, *, return_rows=False):
    path = root / "normal_parts_context_route_results.json"
    baseline = previous(root, path, return_rows=True)
    base = json.loads(path.read_text())
    reference = read_report(root / "normal_parts_linked_scan_results.json.xz")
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
            rows = compare(prior, data[s][product], base[s][product])
            if return_rows:
                out[s][product] = rows["votes_2"]
                continue
            out[s][product] = {m: metrics(r) for m, r in rows.items()}
            if data[s][product] is not None:
                alarms = structural_alarms(data[s][product], reference[product][s])
                for mode, count in alarms.items():
                    out[s][product][mode]["structural_alarms"] = count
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
        default=Path("normal_parts_neural_cut_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
