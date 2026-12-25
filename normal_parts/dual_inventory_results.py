"""Audit mobile population selection and replay on the five-product benchmark."""

import argparse
import json
import math
from pathlib import Path

from .dual_inventory import select, supported
from .landmark_contrast_results import metrics
from .neighbor_strip_results import replay
from .peak_overflow_results import run as previous
from .verified_pair_results import validate

METHODS = (
    "prior",
    "count",
    "shuffle",
    "normal",
    "restore",
    "shortage",
    "pair",
    "joint",
)


def compare(record, prior):
    rows = {m: prior.copy() for m in METHODS}
    if record is None:
        return rows
    if record["images"].keys() != prior.keys() or not supported(record["validation"]):
        raise ValueError("Missing images or unsupported population")
    paired = record["axis"] is not None
    allowed = {"count", "shuffle", "normal", "restore"}
    if record["minimum"] is not None:
        if not math.isfinite(record["minimum"]) or record["landmarks"] < 2:
            raise ValueError("Invalid normal cutoff")
        allowed.add("short")
    if paired:
        if record["landmarks"] != 2 or "short" not in allowed:
            raise ValueError("Missing paired landmarks")
        allowed.add("axis")
    for k, (t, maps) in record["images"].items():
        if t != prior[k][0] or not maps.keys() <= allowed:
            raise ValueError("Inconsistent image or population")
        for h, p in maps.values():
            validate([t, h, p], prior[k][0])
            if not p:
                raise ValueError("Empty candidate")
        for mode, r in rows.items():
            name = select(maps, paired, mode)
            if name != "prior":
                r[k] = [t, *maps.get(name, [0, 0])]
    return rows


def run(root, archive, *, return_rows=False):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = previous(
        root, root / "normal_parts_peak_overflow_results.json", return_rows=True
    )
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
            rows = compare(data[s][p], earlier["confirmed"])
            if return_rows:
                out[s][p] = rows["joint"]
                continue
            out[s][p] = {m: metrics(r) for m, r in rows.items()}
            for mode, r in rows.items():
                total.setdefault(mode, {}).update({(p, k): v for k, v in r.items()})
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
        default=Path("normal_parts_dual_inventory_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
