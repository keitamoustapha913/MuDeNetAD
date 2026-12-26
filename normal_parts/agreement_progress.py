"""Audit the weighted vote and the five-product application of the selected rule."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .agreement_inspector import STARTS
from .agreement_weight import analysis
from .detail_progress import comparison
from .repair_audit import change
from .start_votes import evaluate
from .substance_results import read, summarize
from .verified_pair_results import validate


def group(root, offset=0):
    base = comparison(root)[0]
    name = f"agreement_{offset}" if offset else "detail_votes"
    data = read(root / f"normal_parts_{name}.json.xz")
    if data.keys() != base["42"].keys():
        raise ValueError("Unexpected coverage")
    reference = read(root / "normal_parts_detail_votes.json.xz") if offset else data
    for key, hist in data.items():
        if sum(hist[1]) != base["42"][key][0] or sum(map(sum, hist)) != sum(
            map(sum, reference[key])
        ):
            raise ValueError("Incorrect pixel totals")
    starts = tuple(str(s + offset) for s in STARTS)
    if not offset:
        raw = evaluate(data, base, starts)
    else:
        import numpy as np

        from .start_votes import counts

        raw = {
            s: {
                k: counts(np.asarray(hist), (s,), 1, starts) for k, hist in data.items()
            }
            for s in starts
        }
    modes = analysis(data)
    selected = modes["median_0.4"]
    return selected, {
        "plain": {name: summarize(rows) for name, rows in raw.items()},
        "weighted": {name: summarize(rows) for name, rows in modes.items()},
        "effect": {s: change(rows, selected) for s, rows in base.items()},
    }


def progress(root, offset=0, live=None):
    mobile, comparison_data = group(root, offset)
    earlier = verified_rows(root)[0]["42"]
    earlier["breakfast_box"] = read(root / "normal_parts_density_live.json.xz")["42"][
        "images"
    ]
    earlier["screw_bag"] = mobile
    if live is not None:
        for key, rows in earlier.items():
            if key == "screw_bag":
                continue
            record = read(live / f"{key}.json.xz")
            if (
                record["fits"] != 1
                or record["route"] == "mobile"
                or record["images"].keys() != rows.keys()
            ):
                raise ValueError("Unexpected fit or coverage")
            for k, row in record["images"].items():
                validate(row, rows[k][0])
            if record["images"] != rows:
                raise ValueError(f"Different fitted counts for {key}")
    reports = {k: summarize(rows) for k, rows in earlier.items()}
    passed = sum(
        v[key]["passed"]
        for v in reports.values()
        for key in ("logical_anomalies", "combined", "structural_anomalies")
    )
    combined = summarize(
        {
            k.replace("/", f"/{p}/", 1): v
            for p, rows in earlier.items()
            for k, v in rows.items()
        }
    )
    return {
        "products": reports,
        "overall": combined,
        "passes": passed,
        "comparison": comparison_data,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    print(json.dumps(progress(Path("."), args.offset, args.verify), allow_nan=False))
