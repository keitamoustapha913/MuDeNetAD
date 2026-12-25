"""Test reflection and translation confirmation only on products with two learned populations."""

import json
from pathlib import Path

import numpy as np

from .dual_inventory_results import compare
from .landmark_contrast_results import metrics


def confirm(record, views, *, shifted=False):
    columns = [0, 4, 5, 6] if shifted else [0, 1, 2, 3]
    val = np.asarray(views["val"])
    if (
        val.ndim != 2
        or val.shape[1] != 7
        or not np.isfinite(val).all()
        or val[:, 0].min() != record["minimum"]
    ):
        raise ValueError("Different normal fit")
    if views["images"].keys() != record["images"].keys():
        raise ValueError("Different test coverage")
    limit = val[:, columns].max(1).min()
    images = {}
    for key, (t, maps) in record["images"].items():
        scores = np.asarray(views["images"][key])
        if (
            scores.shape != (7,)
            or not np.isfinite(scores).all()
            or (scores[0] < record["minimum"]) != ("short" in maps)
        ):
            raise ValueError("Different shortage decision")
        kept = maps.copy()
        if scores[columns].max() >= limit:
            kept.pop("short", None)
        images[key] = [t, kept]
    return record | {"images": images}


def report(root):
    base = json.loads((root / "normal_parts_dual_inventory_results.json").read_text())
    views = json.loads((root / "normal_parts_dual_views_results.json").read_text())
    out = {}
    for seed, products in base.items():
        for product, r in products.items():
            if r is None or r["axis"] is None:
                continue
            adjusted = confirm(r, views[seed][product])
            blank = {k: [t, 0, 0] for k, (t, _) in r["images"].items()}
            out[seed, product] = {
                m: metrics(compare(data, blank)["joint"])
                for m, data in (
                    ("original", r),
                    ("reflected", adjusted),
                    ("shifted", confirm(r, views[seed][product], shifted=True)),
                )
            }
    return out


if __name__ == "__main__":
    for key, value in report(Path(".")).items():
        print(key, value)
