"""Measure projections on missing-only alarms where normal separators are reliable."""

import argparse
import json
from pathlib import Path

import numpy as np

from .landmark_contrast_results import metrics
from .neighbor_strip_results import replay
from .peak_overflow_results import run as previous
from .verified_pair_results import validate

METHODS = ("midpoint", "midpoint_registered", "edge", "edge_registered")


def compare(record, prior, density, strip):
    rows = {"confirmed": prior, **{m: prior.copy() for m in METHODS}}
    if not record:
        return rows
    expected = {k: v for k, v in density["images"].items() if v[1] and not v[2]}
    if record.keys() != expected.keys():
        raise ValueError("Different missing-only alarms")
    model = strip["learned"]
    active = np.asarray(model["low"]) > model["high"]
    for k, (t, ids, maps) in record.items():
        if (
            ids != expected[k][1]
            or [t, *expected[k][3]["learned"]] != prior[k]
            or set(maps) != set(METHODS)
        ):
            raise ValueError("Inconsistent missing positions")
        for mode, (h, p) in maps.items():
            validate([t, h, p], prior[k][0])
            if not p:
                raise ValueError("Empty projection")
            if active.mean() > 0.5:
                rows[mode][k] = [t, h, p]
    return rows


def run(root, archive):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = previous(
        root, root / "normal_parts_peak_overflow_results.json", return_rows=True
    )
    density = load("slot_density")
    strip = load("neighbor_strip")
    context = load("ray_context")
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
    for s, products in base.items():
        out[s] = {}
        total = {}
        for p, b in products.items():
            _, earlier = replay(strip[s][p], b, context[s][p]["fixed"])
            rows = compare(data[s][p], earlier["confirmed"], density[s][p], strip[s][p])
            out[s][p] = {m: metrics(r) for m, r in rows.items()}
            for mode, r in rows.items():
                total.setdefault(mode, {}).update({(p, k): v for k, v in r.items()})
        out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_neighbor_cell_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
