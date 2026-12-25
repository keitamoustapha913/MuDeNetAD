"""Compare learned context routes and count localized defects without whole frames."""

import argparse
import json
from pathlib import Path

from .context_route import supported
from .landmark_contrast_results import metrics
from .origin_inventory_results import run as previous
from .verified_pair_results import validate

CHECKS = ("prior", "local", "combined", "confirmed", "path")
METHODS = ("before", *CHECKS, "fill", "fallback", "span_only")


def compare(prior, record):
    rows = {m: prior.copy() for m in METHODS}
    if record is None:
        return rows
    for pair in record["evidence"]:
        for item in pair:
            weak, other = item["stats"]
            if not (
                0 <= item["mean"] <= 1
                and 0 <= item["se"] <= 1
                and item["reliable"] == (other < 0 and weak > -other)
            ):
                raise ValueError("Invalid normal link evidence")
    if record["links"] != supported(record["evidence"]):
        raise ValueError("Changed context selection")
    if "images" not in record:
        if "span" in record:
            raise ValueError("Missing context predictions")
        return rows
    if not record["links"] or record["images"].keys() != prior.keys():
        raise ValueError("Different context coverage")
    for key, (t, area, maps) in record["images"].items():
        if not maps.keys() <= set(CHECKS) or t != prior[key][0] or not 0 <= t <= area:
            raise ValueError("Different test image")
        for mode in CHECKS:
            h, p = maps.get(mode, [0, 0])
            validate([t, h, p], t)
            if p + t - h > area:
                raise ValueError("Impossible union")
            rows[mode][key] = [t, h, p]
        if not prior[key][2]:
            rows["fill"][key] = rows["path"][key]
        if "path" in maps:
            rows["fallback"][key] = rows["path"][key]
        if record["span"]:
            rows["span_only"][key] = rows["path"][key]
    return rows


def run(root, archive, *, return_rows=False):
    path = root / "normal_parts_origin_inventory_results.json"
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
            if return_rows:
                out[s][product] = rows["path"]
                continue
            out[s][product] = {m: metrics(r) for m, r in rows.items()}
            record = data[s][product]
            if record and "images" in record:
                partial = {k for k, (t, a, _) in record["images"].items() if t < a}
                if len(partial) < len(prior) and any(prior[k][0] for k in partial):
                    out[s][product + "_partial"] = {
                        m: metrics({k: v for k, v in r.items() if k in partial})
                        for m, r in rows.items()
                    }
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
        default=Path("normal_parts_context_route_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
