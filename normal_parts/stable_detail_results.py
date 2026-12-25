"""Cross-check full-region alarms against independent normal contrast estimates."""

import argparse
import json
from pathlib import Path

from .fine_surface_results import evaluate, rotated
from .logical_scan_results import summarize
from .patch_balance_results import read
from .verified_pair_results import validate


def refine_counts(prior, inventory, evidence):
    if prior.keys() != inventory["images"].keys():
        raise ValueError("Incomplete inventory")
    out = prior.copy()
    for k, (truth, original, event) in inventory["images"].items():
        validate([truth, *original], prior[k][0])
        if event is None:
            continue
        complete, confidence, _, residual, _ = event
        if not complete or confidence < inventory["limit"] or residual[1]:
            continue
        if prior[k] != [truth, *original]:
            raise ValueError("Different full-region prediction")
        proposal = evidence["images"][k][1].get("1.0")
        if proposal and 0 < proposal[1] < original[1]:
            out[k] = [truth, *proposal]
    return out


def errors(rows):
    """Separate no prediction from an alarm in the wrong place."""
    damaged = [v for k, v in rows.items() if k.startswith("structural_anomalies/")]
    # Diagnostic upper bound only. No replacements enter the detector.
    clean = sum(n for k, (_, _, n) in rows.items() if k.startswith("good/"))
    hits = sum(h if n else t for t, h, n in damaged)
    denominator = clean + sum(t + (n or t) for t, h, n in damaged)
    return {
        "empty": sum(n == 0 for _, _, n in damaged),
        "wrong_location": sum(n > 0 and h == 0 for _, h, n in damaged),
        "unmarked_pixels": sum(t - h for t, h, _ in damaged),
        "excess_pixels": sum(n - h for _, h, n in damaged),
        "clean_pixels": clean,
        "empty_only_ceiling": 200 * hits / denominator if denominator else None,
    }


def run(root, archive, live=None):
    base = read(root / "normal_parts_registered_live.json.xz")
    angles = read(root / "normal_parts_role_rotation_results.json.xz")
    guard = json.loads((root / "normal_parts_material_guard_results.json").read_text())
    data = (
        {p: read(archive / f"42-{p}.json.xz") for p in base["42"]}
        if archive.is_dir()
        else read(archive)
    )
    results = {}
    for s, products in base.items():
        if products.keys() != data.keys():
            raise ValueError("Incomplete product coverage")
        results[s] = {}
        total = {}
        for p, record in products.items():
            prior = rotated(record, angles[s])
            comparisons = evaluate(prior, data[p])
            selected = prior
            if record["route"] == "material":
                selected = refine_counts(prior, guard[s], data[p])
                if live is not None:
                    check = (
                        json.loads((live / f"{s}.json").read_text())
                        if live.is_dir()
                        else read(live)[s]
                    )
                    if check != {**record, "images": selected}:
                        raise ValueError("Integrated material predictions differ")
            comparisons["narrow"] = selected
            results[s][p] = {m: summarize(rows) for m, rows in comparisons.items()}
            results[s][p]["error_analysis"] = errors(selected)
            results[s][p]["changed"] = [k for k in prior if selected[k] != prior[k]]
            for m, rows in comparisons.items():
                total.setdefault(m, {}).update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        results[s]["overall"] = {m: summarize(rows) for m, rows in total.items()}
    return data if archive.is_dir() else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_stable_detail_results.json.xz"),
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
